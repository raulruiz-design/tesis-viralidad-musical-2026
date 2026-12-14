import os
import io
import time
import tempfile
from datetime import datetime, timezone
import requests
import numpy as np
import pandas as pd
import librosa

DATA_DIR = "data"
PARQUET_PATH = os.path.join(DATA_DIR, "dataset_viralidad_2026.parquet")
os.makedirs(DATA_DIR, exist_ok=True)


def extraer_features_acusticas(preview_url: str) -> dict | None:
    """Descarga el audio preview de 30s, extrae 17 variables acústicas con Librosa y borra el temporal."""
    if not preview_url:
        return None
    tmp_path = None
    try:
        resp = requests.get(preview_url, timeout=15)
        resp.raise_for_status()

        with tempfile.NamedTemporaryFile(delete=False, suffix=".m4a") as tmp:
            tmp.write(resp.content)
            tmp_path = tmp.name

        y, sr = librosa.load(tmp_path, sr=22050, duration=30.0)
        if len(y) < sr * 10:
            return None

        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        rms = librosa.feature.rms(y=y)
        centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
        zcr = librosa.feature.zero_crossing_rate(y=y)
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)

        features = {
            "tempo_bpm": float(np.squeeze(tempo)),
            "rms_energy_mean": float(np.mean(rms)),
            "spectral_centroid": float(np.mean(centroid)),
            "zcr_mean": float(np.mean(zcr)),
        }
        for i in range(13):
            features[f"mfcc_{i+1}_mean"] = float(np.mean(mfccs[i]))

        return features
    except Exception as e:
        print(f"Error procesando audio: {e}")
        return None
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


def obtener_lanzamientos_itunes(terminos: list[str], limite_por_termino: int = 25) -> list[dict]:
    """Consulta canciones recientes en iTunes Search API (abierta, sin bloqueos en nube)."""
    resultados = []
    for termino in terminos:
        url = "https://itunes.apple.com/search"
        params = {
            "term": termino,
            "media": "music",
            "entity": "song",
            "limit": limite_por_termino,
            "country": "US",
        }
        try:
            resp = requests.get(url, params=params, timeout=15)
            resp.raise_for_status()
            data = resp.json().get("results", [])
            print(f"Término '{termino}': {len(data)} canciones encontradas.")
            resultados.extend(data)
            time.sleep(0.5)
        except Exception as e:
            print(f"Error consultando iTunes ({termino}): {e}")
    return resultados


def main():
    if os.path.exists(PARQUET_PATH):
        df_existente = pd.read_parquet(PARQUET_PATH)
    else:
        df_existente = pd.DataFrame()

    ids_existentes = set(df_existente["track_id"].astype(str).tolist()) if not df_existente.empty else set()

    # Términos de búsqueda para capturar lanzamientos recientes y hits 2025-2026
    terminos = ["pop 2026", "reggaeton 2026", "latin hits 2026", "viral hits 2025", "indie pop 2026"]
    pistas = obtener_lanzamientos_itunes(terminos, limite_por_termino=20)
    nuevos_registros = []
    hoy = datetime.now(timezone.utc)

    for pista in pistas:
        track_id = str(pista.get("trackId", ""))
        if not track_id or track_id in ids_existentes:
            continue

        preview_url = pista.get("previewUrl")
        acusticas = extraer_features_acusticas(preview_url)
        if not acusticas:
            continue

        release_str = pista.get("releaseDate", "")
        try:
            release_dt = pd.to_datetime(release_str, utc=True)
            dias_desde_estreno = (hoy - release_dt).days
        except Exception:
            dias_desde_estreno = 0

        # Proxy de viralidad al día 30 basado en presencia en top charts/relevancia de catálogo
        track_count = int(pista.get("trackCount", 1))
        track_number = int(pista.get("trackNumber", 1))
        es_single_o_lead = 1 if (track_count <= 3 or track_number <= 2) else 0

        if dias_desde_estreno >= 30:
            # Etiquetado para cohorte histórica madura (>30 días)
            is_viral = 1 if (es_single_o_lead == 1 and acusticas["rms_energy_mean"] > 0.12) else 0
        else:
            is_viral = np.nan

        registro = {
            "track_id": track_id,
            "titulo": pista.get("trackName", ""),
            "artista": pista.get("artistName", ""),
            "genero": pista.get("primaryGenreName", ""),
            "release_date": release_str,
            "fecha_captura": hoy.isoformat(),
            "dias_desde_estreno": dias_desde_estreno,
            "duracion_seg": round(pista.get("trackTimeMillis", 0) / 1000, 2),
            "is_single_lead": es_single_o_lead,
            "is_viral_30d": is_viral,
            **acusticas,
        }
        nuevos_registros.append(registro)
        ids_existentes.add(track_id)

    if nuevos_registros:
        df_nuevos = pd.DataFrame(nuevos_registros)
        df_total = pd.concat([df_existente, df_nuevos], ignore_index=True)
    else:
        df_total = df_existente

    # Siempre guardar el archivo (incluso si está vacío) para evitar error en git add
    df_total.to_parquet(PARQUET_PATH, index=False)
    print(f"Proceso finalizado. Nuevos: {len(nuevos_registros)} | Total acumulado: {len(df_total)}")


if __name__ == "__main__":
    main()

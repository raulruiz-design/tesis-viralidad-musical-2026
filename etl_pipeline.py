import os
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


def obtener_top_charts_activos(paises: list[str] = ["us", "pe", "mx"], limite: int = 100) -> dict[str, dict]:
    """Obtiene el Top Songs actual en tiempo real (canciones que suenan HOY, sin importar el año)."""
    top_tracks = {}
    for pais in paises:
        url = f"https://itunes.apple.com/{pais}/rss/topsongs/limit={limite}/json"
        try:
            resp = requests.get(url, timeout=15)
            resp.raise_for_status()
            entries = resp.json().get("feed", {}).get("entry", [])
            for rank_idx, entry in enumerate(entries, start=1):
                track_id = str(entry.get("id", {}).get("attributes", {}).get("im:id", ""))
                if not track_id:
                    continue
                # Buscar URL de preview dentro de los links de la entrada RSS
                preview_url = ""
                for link in entry.get("link", []):
                    attrs = link.get("attributes", {})
                    if attrs.get("type") == "audio/x-m4a" or "audio" in attrs.get("type", ""):
                        preview_url = attrs.get("href", "")
                        break

                if track_id not in top_tracks:
                    top_tracks[track_id] = {
                        "track_id": track_id,
                        "titulo": entry.get("im:name", {}).get("label", ""),
                        "artista": entry.get("im:artist", {}).get("label", ""),
                        "genero": entry.get("category", {}).get("attributes", {}).get("label", ""),
                        "release_date": entry.get("im:releaseDate", {}).get("label", ""),
                        "preview_url": preview_url,
                        "mejor_rank_chart": rank_idx,
                        "pais_chart": pais.upper(),
                    }
            print(f"Chart activo {pais.upper()}: {len(entries)} canciones leídas.")
            time.sleep(0.4)
        except Exception as e:
            print(f"Error leyendo chart RSS ({pais}): {e}")
    return top_tracks


def obtener_estrenos_recientes(terminos: list[str], limite_por_termino: int = 40) -> list[dict]:
    """Consulta canciones recientes en iTunes Search API para poblar estrenos 2025-2026."""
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
            resultados.extend(resp.json().get("results", []))
            time.sleep(0.4)
        except Exception as e:
            print(f"Error consultando iTunes ({termino}): {e}")
    return resultados


def main():
    hoy = datetime.now(timezone.utc)

    # 1. Consultar qué canciones están sonando HOY en los Top Charts (US, PE, MX)
    top_activos = obtener_top_charts_activos(paises=["us", "pe", "mx"], limite=100)
    ids_top_hoy = set(top_activos.keys())

    # 2. Cargar dataset previo y depurar canciones antiguas (< 2025) que NO estén en el Top activo hoy
    if os.path.exists(PARQUET_PATH):
        df_existente = pd.read_parquet(PARQUET_PATH)
        if not df_existente.empty:
            es_reciente = pd.to_datetime(df_existente["release_date"], utc=True, errors="coerce").dt.year >= 2025
            es_top_hoy = df_existente["track_id"].astype(str).isin(ids_top_hoy)
            df_existente = df_existente[es_reciente | es_top_hoy].copy()
            # Actualizar etiqueta a 1 si una canción previa entró hoy al Top activo
            df_existente.loc[es_top_hoy, "is_viral_30d"] = 1.0
    else:
        df_existente = pd.DataFrame()

    ids_existentes = set(df_existente["track_id"].astype(str).tolist()) if not df_existente.empty else set()
    nuevos_registros = []

    # 3. Procesar Fuente A: Canciones en el Top Chart Activo Hoy (incluye catálogo vigente como 2017 si sigue sonando)
    for track_id, info in top_activos.items():
        if track_id in ids_existentes:
            continue

        acusticas = extraer_features_acusticas(info["preview_url"])
        if not acusticas:
            continue

        try:
            release_dt = pd.to_datetime(info["release_date"], utc=True)
            dias_desde_estreno = (hoy - release_dt).days
            cohorte = "Estreno_2025_2026" if release_dt.year >= 2025 else "Catalogo_Vigente_Hoy"
        except Exception:
            dias_desde_estreno = 0
            cohorte = "Top_Activo_Hoy"

        nuevos_registros.append({
            "track_id": track_id,
            "titulo": info["titulo"],
            "artista": info["artista"],
            "genero": info["genero"],
            "release_date": info["release_date"],
            "fecha_captura": hoy.isoformat(),
            "dias_desde_estreno": dias_desde_estreno,
            "cohorte": cohorte,
            "is_viral_30d": 1.0,  # Confirmado: suena hoy en Top Charts
            **acusticas,
        })
        ids_existentes.add(track_id)

    # 4. Procesar Fuente B: Estrenos 2025-2026 (para tener tanto no-virales como estrenos recientes a predecir)
    terminos = [
        "pop 2026", "reggaeton 2026", "latin 2026", "trap 2026", "indie 2026",
        "hip hop 2026", "electronic 2026", "r&b 2026", "rock 2026", "salsa 2026",
        "pop 2025", "reggaeton 2025", "latin 2025", "urban 2025"
    ]
    estrenos = obtener_estrenos_recientes(terminos, limite_por_termino=40)

    for pista in estrenos:
        track_id = str(pista.get("trackId", ""))
        if not track_id or track_id in ids_existentes:
            continue

        release_str = pista.get("releaseDate", "")
        try:
            release_dt = pd.to_datetime(release_str, utc=True)
            # Solo aceptar lanzamientos de 2025 o 2026 si no están en el Top Chart activo
            if release_dt.year < 2025:
                continue
            dias_desde_estreno = (hoy - release_dt).days
        except Exception:
            continue

        acusticas = extraer_features_acusticas(pista.get("previewUrl"))
        if not acusticas:
            continue

        # Si está en Top Chart hoy -> 1.0; si tiene >= 30 días fuera del Top -> 0.0; si tiene < 30 días -> NaN (a predecir)
        if track_id in ids_top_hoy:
            is_viral = 1.0
        elif dias_desde_estreno >= 30:
            is_viral = 0.0
        else:
            is_viral = np.nan

        nuevos_registros.append({
            "track_id": track_id,
            "titulo": pista.get("trackName", ""),
            "artista": pista.get("artistName", ""),
            "genero": pista.get("primaryGenreName", ""),
            "release_date": release_str,
            "fecha_captura": hoy.isoformat(),
            "dias_desde_estreno": dias_desde_estreno,
            "cohorte": "Estreno_2025_2026",
            "is_viral_30d": is_viral,
            **acusticas,
        })
        ids_existentes.add(track_id)

    if nuevos_registros:
        df_nuevos = pd.DataFrame(nuevos_registros)
        df_total = pd.concat([df_existente, df_nuevos], ignore_index=True)
    else:
        df_total = df_existente

    df_total.to_parquet(PARQUET_PATH, index=False)
    print(f"Finalizado. Nuevos: {len(nuevos_registros)} | Total acumulado: {len(df_total)}")
    if not df_total.empty:
        print(df_total["cohorte"].value_counts())
        print(df_total["is_viral_30d"].value_counts(dropna=False))


if __name__ == "__main__":
    main()


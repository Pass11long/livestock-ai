"""Livestock AI: deteksi foto dan penghitungan ternak kumulatif pada video."""
import os
import tempfile
import time
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

from counting import CumulativeCounter, LABELS, canonical

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "best.pt"

st.set_page_config(
    page_title="Livestock AI | Deteksi Ternak",
    page_icon="🐄",
    layout="wide",
)

st.title("🐄 Livestock AI — Deteksi dan Penghitungan Ternak")
st.caption(
    "Pilih foto untuk menghitung ternak dalam satu gambar, "
    "atau pilih video untuk menghitung ternak unik sepanjang rekaman."
)

if not WEIGHTS.exists():
    st.error("File model best.pt tidak ditemukan. Letakkan best.pt satu folder dengan app.py.")
    st.stop()

# Pilihan jenis masukan
mode = st.radio(
    "Pilih jenis pengujian",
    ["Foto", "Video"],
    horizontal=True,
    help="Foto menganalisis satu gambar. Video memproses rekaman dan menggunakan pelacakan ID.",
)

with st.sidebar:
    st.header("⚙️ Pengaturan deteksi")

    confidence = st.slider(
        "Batas keyakinan deteksi",
        min_value=0.05,
        max_value=0.90,
        value=0.25,
        step=0.05,
        help=(
            "Seberapa yakin AI sebelum sebuah objek ditampilkan. "
            "Nilai lebih tinggi membuat AI lebih selektif, tetapi objek bisa terlewat. "
            "Mulai dari 0,25."
        ),
    )

    resolution = st.select_slider(
        "Ukuran pemrosesan gambar",
        options=[480, 640, 800, 960, 1280],
        value=960,
        help=(
            "Ukuran gambar saat diproses AI. Nilai lebih besar dapat membantu objek kecil, "
            "tetapi pemrosesan lebih lambat dan memakai lebih banyak memori. "
            "Jika laptop lambat, coba 640."
        ),
    )

    iou = st.slider(
        "Pengaturan pemisahan kotak deteksi (IoU)",
        min_value=0.20,
        max_value=0.90,
        value=0.55,
        step=0.05,
        help=(
            "Mengatur kapan dua kotak yang saling bertumpuk dianggap menunjuk objek yang sama. "
            "Nilai lebih rendah lebih ketat menghapus kotak bertumpuk. "
            "Mulai dari 0,55 jika belum yakin."
        ),
    )

    if mode == "Video":
        st.divider()
        st.subheader("Pengaturan khusus video")
        min_frames = st.slider(
            "Jumlah kemunculan minimum sebelum dihitung",
            min_value=1,
            max_value=15,
            value=3,
            step=1,
            help=(
                "Satu ID hewan harus terlihat pada sejumlah frame ini sebelum masuk total. "
                "Nilai 3 membantu mengurangi deteksi sesaat. "
                "Jika hewan hanya muncul sebentar, turunkan nilainya."
            ),
        )
        preview_every = st.slider(
            "Perbarui tampilan setiap berapa frame",
            min_value=1,
            max_value=30,
            value=6,
            step=1,
            help=(
                "Mengatur seberapa sering pratinjau di layar diperbarui, bukan seberapa sering AI mendeteksi. "
                "Nilai lebih besar biasanya membuat pemrosesan lebih ringan."
            ),
        )
    else:
        st.info("Pengaturan jumlah kemunculan dan pembaruan frame hanya berlaku untuk video.")

st.divider()

def count_classes(results):
    counts = {key: 0 for key in LABELS}
    rows = []
    boxes = results.boxes
    if boxes is None:
        return counts, rows

    for box in boxes:
        class_name = canonical(results.names[int(box.cls.item())])
        if class_name is None:
            continue
        confidence_value = float(box.conf.item())
        counts[class_name] += 1
        rows.append({
            "Jenis ternak": LABELS[class_name],
            "Keyakinan AI": round(confidence_value, 3),
        })
    return counts, rows


def show_count_metrics(counts, title_prefix="Jumlah"):
    cols = st.columns(4)
    cols[0].metric(f"{title_prefix} sapi", counts["cow"])
    cols[1].metric(f"{title_prefix} kambing", counts["goat"])
    cols[2].metric(f"{title_prefix} domba", counts["sheep"])
    cols[3].metric("Total ternak", sum(counts.values()))


def annotate(frame, results, counter=None):
    boxes = results.boxes
    if boxes is None:
        return frame

    colors = {"cow": (60, 190, 60), "goat": (230, 155, 45), "sheep": (195, 100, 200)}
    for box in boxes:
        cls = canonical(results.names[int(box.cls.item())])
        if cls is None:
            continue

        track_id = None
        if box.id is not None:
            track_id = int(box.id.item())

        if counter is not None and track_id is not None and track_id in counter.tracks:
            state = counter.tracks[track_id]
            cls = state.counted_class or state.label() or cls

        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        color = colors[cls]
        label = f"{LABELS[cls]} {float(box.conf.item()):.2f}"
        if track_id is not None:
            confirmed = (
                counter is not None
                and track_id in counter.tracks
                and counter.tracks[track_id].counted_class is not None
            )
            label += f" ID:{track_id} {'TERHITUNG' if confirmed else 'DILACAK'}"

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            frame,
            label,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            color,
            2,
        )
    return frame


if mode == "Foto":
    upload = st.file_uploader(
        "Unggah foto ternak",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        help="Pilih satu foto. Format yang didukung: JPG, JPEG, PNG, BMP, atau WEBP.",
    )

    if upload is None:
        st.info("Unggah satu foto ternak untuk memulai pengujian.")
        st.stop()

    try:
        image = Image.open(upload).convert("RGB")
        image_rgb = __import__("numpy").array(image)
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

        if st.button("🔍 Deteksi ternak pada foto", type="primary"):
            with st.spinner("AI sedang memeriksa foto..."):
                model = YOLO(str(WEIGHTS))
                result = model.predict(
                    source=image_bgr,
                    conf=confidence,
                    iou=iou,
                    imgsz=resolution,
                    verbose=False,
                )[0]

            counts, rows = count_classes(result)
            annotated = annotate(image_bgr.copy(), result)
            annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

            st.success("Pemeriksaan foto selesai.")
            show_count_metrics(counts)
            left, right = st.columns(2)
            with left:
                st.subheader("Foto asli")
                st.image(image_rgb, use_container_width=True)
            with right:
                st.subheader("Hasil deteksi AI")
                st.image(annotated_rgb, use_container_width=True)

            st.subheader("Rincian objek yang terdeteksi")
            if rows:
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            else:
                st.warning(
                    "Tidak ada sapi, kambing, atau domba yang terdeteksi. "
                    "Coba periksa kualitas foto atau turunkan batas keyakinan deteksi."
                )

            output_image = Image.fromarray(annotated_rgb)
            from io import BytesIO
            buffer = BytesIO()
            output_image.save(buffer, format="JPEG", quality=95)
            st.download_button(
                "⬇️ Unduh foto hasil deteksi",
                data=buffer.getvalue(),
                file_name="hasil_deteksi_livestock.jpg",
                mime="image/jpeg",
            )
    except Exception as error:
        st.error(f"Foto tidak dapat diproses: {type(error).__name__}: {error}")

else:
    upload = st.file_uploader(
        "Unggah video ternak",
        type=["mp4", "mov", "avi", "mkv"],
        help="Pilih video rekaman. Format yang didukung: MP4, MOV, AVI, atau MKV.",
    )

    if upload is None:
        st.info("Unggah video ternak untuk memulai pengujian.")
        st.stop()

    st.warning(
        "Total pada video dihitung berdasarkan ID pelacakan. "
        "Jika satu hewan kehilangan ID lalu mendapat ID baru, hewan tersebut mungkin terhitung dua kali. "
        "Hewan yang tidak cukup lama terlihat juga bisa terlewat.",
        icon="⚠️",
    )

    if not st.button("▶️ Proses video dan hitung total ternak", type="primary"):
        st.stop()

    video_path = None
    cap = None
    counter = CumulativeCounter(min_frames=min_frames)
    start_time = time.perf_counter()

    try:
        suffix = Path(upload.name).suffix.lower()
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            temp_file.write(upload.getvalue())
            video_path = temp_file.name

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            st.error("Video tidak dapat dibuka. Coba gunakan video MP4 (H.264).")
            st.stop()

        fps = cap.get(cv2.CAP_PROP_FPS)
        if not (0 < fps <= 240):
            fps = 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        model = YOLO(str(WEIGHTS))
        frame_number = 0
        metric_cols = st.columns(4)
        metric_slots = [col.empty() for col in metric_cols]
        visible_text = st.empty()
        frame_holder = st.empty()
        status = st.empty()
        progress = st.progress(0)

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame_number += 1
            result = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                conf=confidence,
                iou=iou,
                imgsz=resolution,
                verbose=False,
            )[0]

            detections = []
            if result.boxes is not None:
                for box in result.boxes:
                    class_name = canonical(result.names[int(box.cls.item())])
                    if class_name is not None:
                        detections.append({
                            "id": int(box.id.item()) if box.id is not None else None,
                            "cls": class_name,
                            "conf": float(box.conf.item()),
                        })

            counter.update(detections, fps=fps)

            if (
                frame_number == 1
                or frame_number % preview_every == 0
                or (total_frames and frame_number == total_frames)
            ):
                annotated = annotate(frame.copy(), result, counter)
                frame_holder.image(
                    cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                    use_container_width=True,
                )

                cumulative = counter.cumulative()
                metric_slots[0].metric("Total sapi", cumulative["cow"])
                metric_slots[1].metric("Total kambing", cumulative["goat"])
                metric_slots[2].metric("Total domba", cumulative["sheep"])
                metric_slots[3].metric("Total seluruh ternak", sum(cumulative.values()))

                visible = counter.current()
                visible_text.caption(
                    "Terlihat pada frame ini: "
                    f"Sapi {visible['cow']} | Kambing {visible['goat']} | Domba {visible['sheep']}"
                )
                speed = frame_number / max(time.perf_counter() - start_time, 1e-6)
                status.caption(
                    f"Frame {frame_number}/{total_frames or '?'} "
                    f"• Kecepatan proses {speed:.1f} frame/detik"
                )
                if total_frames:
                    progress.progress(min(frame_number / total_frames, 1.0))

        cumulative = counter.cumulative()
        metric_slots[0].metric("Total sapi", cumulative["cow"])
        metric_slots[1].metric("Total kambing", cumulative["goat"])
        metric_slots[2].metric("Total domba", cumulative["sheep"])
        metric_slots[3].metric("Total seluruh ternak", sum(cumulative.values()))

        st.success(
            f"Pemrosesan selesai: {frame_number} frame. "
            f"Total ternak unik menurut pelacakan: {sum(cumulative.values())}."
        )

        st.subheader("📊 Perkembangan total ternak sepanjang video")
        history = pd.DataFrame(counter.history)
        if not history.empty:
            st.line_chart(
                history.set_index("Waktu (detik)")[
                    ["Total Sapi", "Total Kambing", "Total Domba"]
                ]
            )
            st.download_button(
                "⬇️ Unduh riwayat jumlah ternak (CSV)",
                history.to_csv(index=False).encode("utf-8-sig"),
                "riwayat_total_ternak.csv",
                "text/csv",
            )

        st.subheader("📋 Daftar ternak yang berhasil dihitung")
        events = pd.DataFrame(
            counter.events,
            columns=[
                "Frame",
                "Waktu (detik)",
                "Track ID",
                "Jenis ternak",
                "Confidence terakhir",
            ],
        )
        if events.empty:
            st.info("Belum ada ID pelacakan yang memenuhi jumlah kemunculan minimum.")
        else:
            st.dataframe(events, use_container_width=True, hide_index=True)
            st.download_button(
                "⬇️ Unduh daftar ternak terhitung (CSV)",
                events.to_csv(index=False).encode("utf-8-sig"),
                "daftar_ternak_terhitung.csv",
                "text/csv",
            )

        st.caption(
            "Untuk mengevaluasi hasil, bandingkan jumlah AI dengan jumlah hewan unik "
            "yang dihitung secara manual pada video yang sama."
        )

    except Exception as error:
        st.error(f"Video tidak dapat diproses: {type(error).__name__}: {error}")
    finally:
        if cap is not None:
            cap.release()
        if video_path and os.path.exists(video_path):
            os.unlink(video_path)

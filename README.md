# Livestock AI — Deteksi Foto dan Penghitungan Ternak pada Video

## Fitur
- **Mode Foto:** mendeteksi dan menghitung sapi, kambing, dan domba dalam satu gambar.
- **Mode Video:** mendeteksi dan melacak ternak sepanjang video, lalu menghitung ID hewan yang sudah terkonfirmasi.
- Menampilkan hasil deteksi dengan kotak penanda dan label.
- Mengunduh foto hasil deteksi atau laporan CSV dari pemrosesan video.

## Persyaratan
- Windows
- Python 3.10–3.12 (disarankan Python 3.11)
- File `best.pt` berada satu folder dengan `app.py`

## Instalasi dan menjalankan server lokal
Buka folder ini di VS Code, lalu jalankan perintah berikut di Terminal PowerShell:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m streamlit run app.py
```

Buka alamat `http://localhost:8501` di browser.

Jika aktivasi environment diblokir PowerShell, gunakan:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

## Format file
- Foto: JPG, JPEG, PNG, BMP, WEBP.
- Video: MP4, MOV, AVI, MKV. Jika video gagal dibuka, coba MP4 dengan codec H.264.

## Penjelasan pengaturan
1. **Batas keyakinan deteksi:** nilai awal 0,25. Menaikkan nilai membuat AI lebih selektif; menurunkannya dapat menangkap lebih banyak objek, tetapi berisiko menambah deteksi keliru.
2. **Ukuran pemrosesan gambar:** nilai awal 960. Nilai lebih besar dapat membantu objek kecil, tetapi lebih lambat dan membutuhkan memori lebih banyak. Jika laptop lambat, coba 640.
3. **Pengaturan pemisahan kotak deteksi (IoU):** nilai awal 0,55. Mengatur penanganan kotak deteksi yang saling bertumpuk. Gunakan nilai awal terlebih dahulu.
4. **Jumlah kemunculan minimum sebelum dihitung (video saja):** nilai awal 3. Track ID perlu terlihat pada sejumlah frame sebelum masuk total. Nilai lebih tinggi dapat mengurangi deteksi sesaat, tetapi hewan yang muncul sebentar bisa terlewat.
5. **Perbarui tampilan setiap berapa frame (video saja):** nilai awal 6. Hanya mengatur frekuensi pembaruan pratinjau layar; semua frame tetap diproses AI.

## Catatan cara hitung
- Pada **foto**, hasil adalah jumlah objek yang terdeteksi pada satu gambar. Foto berbeda dianalisis secara terpisah; objek yang sama di beberapa foto tidak digabung menjadi satu.
- Pada **video**, ByteTrack mencoba mempertahankan ID hewan antar-frame. Setiap ID yang memenuhi jumlah kemunculan minimum dihitung satu kali.
- Total video adalah perkiraan berdasarkan hasil deteksi dan pelacakan, bukan jaminan jumlah hewan sebenarnya. Jika satu hewan kehilangan ID lalu mendapat ID baru, hewan itu dapat terhitung dua kali. Hewan yang tidak terdeteksi dapat terlewat.

## Pengujian
Gunakan foto/video yang tidak menjadi bagian dari data training. Untuk evaluasi, hitung hewan secara manual dan bandingkan dengan hasil AI. Uji objek tunggal, beberapa hewan terpisah, dan hewan yang saling menutupi.

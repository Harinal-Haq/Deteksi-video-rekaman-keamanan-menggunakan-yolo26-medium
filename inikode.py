import streamlit as st # Library utama untuk membuat dashboard web
import cv2 # Library OpenCV untuk pengolahan gambar dan video
import numpy as np # Untuk operasi matriks (array) pada frame video
from ultralytics import YOLO # Library Deep Learning untuk menjalankan model YOLO
from PIL import Image # Untuk manipulasi gambar jika diperlukan
import time # Untuk menghitung waktu (Timestamp)

# --- KONFIGURASI HALAMAN ---
# Mengatur judul tab browser dan membuat layout menjadi lebar (wide)
st.set_page_config(page_title="DETEKSI KEAMANAN", layout="wide")
st.title("Deteksi Anomali pada Video Keamanan")
# Daftar benda yang tidak ingin dideteksi agar tidak mengganggu tampilan
benda_sampah = {'chair', "airplane",'couch','cell phone', 'toilet', 'bird',
                'surfboard', 'potted plant', 'dining table', 'tvmonitor', 'sports ball','refrigerator'}
# --- LOAD MODEL ---
# Menggunakan cache_resource agar model tidak di-load berulang kali setiap script refresh
@st.cache_resource
def load_model():
    return YOLO('yolo26m.pt') # Memanggil file bobot model versi Medium
model = load_model()

# --- SIDEBAR KONTROL ---
st.sidebar.header("Optimasi & Kontrol")
# Slider untuk mengatur batas minimal akurasi deteksi
threshold = st.sidebar.slider("Sensitivitas", 0.0, 1.0, 0.4)
# Slider untuk meloncati frame guna meringankan beban kerja CPU
skip_frames = st.sidebar.slider("Loncati Frame", 1, 10, 5) 
# Menu pilihan ganda untuk menentukan objek apa yang dianggap "Legal/Normal"
target_objects = st.sidebar.multiselect(
    "OBJEK NORMAL:",
    ['person', 'bicycle', 'car', 'motorcycle', 'dog', 'truck'],
    default=['person']
)

# Widget untuk mengunggah file video dari komputer
upload_file = st.sidebar.file_uploader("Upload Video disini", type=["mp4", "avi", "mov"])

# Membagi layar menjadi 2 kolom (Kolom video 75%, Kolom Log 25%)
col1, col2 = st.columns([3, 1])

if upload_file is not None:
    # Menyimpan file unggahan ke dalam penyimpanan sementara agar bisa dibaca OpenCV
    with open("temp_video.mp4", "wb") as f:
        f.write(upload_file.read())
    
    # Membuka file video menggunakan OpenCV
    cap = cv2.VideoCapture("temp_video.mp4")
    st_frame = col1.empty() # Placeholder untuk menampilkan frame video secara dinamis
    log_placeholder = col2.empty() # Placeholder untuk menampilkan teks log di sisi kanan
    
    anomalies_found = [] # List kosong untuk menampung riwayat anomali
    frame_count = 0 # Counter untuk menghitung urutan frame

    # Looping selama video masih bisa dibaca
    while cap.isOpened():
        ret, frame = cap.read() # Membaca satu frame video
        if not ret: # Jika video habis, hentikan loop
            break

        frame_count += 1
        
        # --- OPTIMASI 1: FRAME SKIPPING ---
        # Hanya memproses frame yang habis dibagi nilai skip_frames
        if frame_count % skip_frames != 0:
            continue

        # Membuat salinan frame asli untuk digambar kotak deteksi
        display_frame = frame.copy() 

        # --- PROSES DETEKSI ---
        # Menjalankan AI untuk mendeteksi objek dengan resolusi input 640px
        results = model.predict(display_frame, conf=threshold, imgsz=640, verbose=False)
        
        for result in results:
            for box in result.boxes:
                class_id = int(box.cls[0]) # Mengambil ID kelas objek
                label = model.names[class_id] # Mengubah ID menjadi nama (misal: 'person')
                
                # --- FILTERING KONTEKS ---
                if label in benda_sampah:
                    continue # Abaikan jika objek termasuk benda sampah
                
                conf = float(box.conf[0]) # Mengambil skor keyakinan (0.0 - 1.0)
                x1, y1, x2, y2 = map(int, box.xyxy[0]) # Koordinat kotak pembatas (Bounding Box)
                
                # --- LOGIKA PENENTUAN STATUS ---
                if label not in target_objects:
                    # Jika objek TIDAK ADA di daftar Normal, maka berikan warna MERAH
                    cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
                    conf_percent = int(conf * 100) # Konversi desimal ke persen bulat
                    cv2.putText(display_frame, f" {label} ({conf_percent}%)", (x1, y1-10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    
                    # Mencatat waktu kejadian anomali
                    timestamp = time.strftime("%H:%M:%S")
                    log_entry = f"[{timestamp}] Anomali: {label} ({conf:.2f})"
                    # Masukkan ke list anomali jika belum ada di catatan
                    if log_entry not in anomalies_found:
                        anomalies_found.append(log_entry)
                else:
                    # Jika objek ADA di daftar Normal, maka berikan warna HIJAU
                    cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    conf_percent = int(conf * 100)
                    cv2.putText(display_frame, f" {label} ({conf_percent}%)", (x1, y1-10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 1)

        # --- OUTPUT KE UI ---
        # Konversi warna dari BGR (OpenCV) ke RGB (Streamlit/Standard)
        frame_rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
        # Menampilkan gambar ke dashboard dengan lebar menyesuaikan kontainer
        st_frame.image(frame_rgb, channels="RGB", use_container_width=True)
        
        # Menampilkan daftar log anomali di kolom sebelah kanan
        with log_placeholder.container():
            st.markdown("### Log Anomali")
            # border=True membuat tampilan log lebih rapi dan terpisah
            with st.container(height=500, border=True):
                if not anomalies_found:
                    st.write("Belum ada anomali.")
                else:
                    # Urutan terbalik agar yang terbaru tetap di paling atas
                    for log in anomalies_found[::-1]: 
                        st.error(log)

    cap.release() # Menutup akses ke file video setelah selesai
    st.success("Analisis Video Selesai")
else:
    # Pesan awal saat user belum mengunggah video
    st.info("Menunggu upload video di sidebar...")
// assets/js/main.js

// Dapatkan elemen-elemen DOM
const cameraFeed = document.getElementById('cameraFeed');
const captureCanvas = document.getElementById('captureCanvas'); // Untuk jepretan kamera
const uploadedPreviewCanvas = document.getElementById('uploadedPreviewCanvas'); // Untuk pratinjau upload
const contextCapture = captureCanvas.getContext('2d');
// const contextUpload = uploadedPreviewCanvas.getContext('2d'); // Tidak lagi diperlukan konteks terpisah

const captureButton = document.getElementById('captureButton');
const retakeButton = document.getElementById('retakeButton');
const cameraToggleButton = document.getElementById('cameraToggleButton'); // Tombol On/Off Kamera
const cameraSwitchButton = document.getElementById('cameraSwitchButton'); // Tombol ganti kamera
const imageUpload = document.getElementById('imageUpload'); // Input file
const uploadButton = document.getElementById('uploadButton'); // Tombol upload

const toggleCameraModeButton = document.getElementById('toggleCameraModeButton');
const toggleUploadModeButton = document.getElementById('toggleUploadModeButton');
const cameraModeSection = document.getElementById('cameraModeSection');
const uploadModeSection = document.getElementById('uploadModeSection');

const predictionText = document.getElementById('predictionText');
const loadingIndicator = document.getElementById('loadingIndicator');
const noCameraMessage = document.getElementById('noCameraMessage');
const messageBox = document.getElementById('messageBox');
const messageText = document.getElementById('messageText');
const messageBoxClose = document.getElementById('messageBoxClose');

let stream = null; // Variabel untuk menyimpan stream kamera
let currentMode = 'camera'; // Mode aktif saat ini: 'camera' atau 'upload'
let isCameraOn = false; // Status kamera
let cameraFacingMode = 'environment'; // Kamera belakang sebagai default
let lastCapturedImageBase64 = null; // Untuk menyimpan gambar terakhir yang diambil/diunggah
let detectionModel = null;
// Resolve relative to the current page so the app also works when deployed
// below the hosting document root (for example, /pilah-ai/prediction.html).
const MODEL_URL = new URL('./models/klasifikasi_sampah.tflite', document.baseURI).href;
const TFLITE_WASM_PATH = 'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs-tflite@0.0.1-alpha.10/wasm/';
const CLASS_NAMES = ['Anorganik', 'Organik'];

// Fungsi untuk menampilkan pesan di modal kustom
function showMessage(message) {
    messageText.textContent = message;
    messageBox.classList.remove('hidden');
}

// Fungsi untuk menyembunyikan pesan modal
if (messageBoxClose) {
    messageBoxClose.addEventListener('click', () => {
        messageBox.classList.add('hidden');
    });
}

// Fungsi untuk menampilkan image (baik dari webcam atau upload) di canvas tertentu
function displayImageOnCanvas(base64Data, canvasElement) {
    const img = new Image();
    img.onload = () => {
        console.log("DEBUG: Gambar dimuat untuk pratinjau. Dimensi asli:", img.naturalWidth, "x", img.naturalHeight);

        // Atur dimensi buffer gambar internal canvas ke dimensi asli gambar
        canvasElement.width = img.naturalWidth;
        canvasElement.height = img.naturalHeight;

        const ctx = canvasElement.getContext('2d');
        ctx.clearRect(0, 0, canvasElement.width, canvasElement.height); // Bersihkan canvas
        
        // Gambar gambar pada dimensi aslinya ke canvas
        ctx.drawImage(img, 0, 0, canvasElement.width, canvasElement.height);
        console.log("DEBUG: Gambar digambar ke canvas.");
        
        canvasElement.classList.remove('hidden');
        // Pastikan elemen canvas itu sendiri ditampilkan sebagai blok dan di tengah oleh CSS
        canvasElement.style.display = 'block'; 
        canvasElement.style.margin = '0 auto'; 

        // Sembunyikan feed kamera jika gambar ditampilkan (khusus mode kamera)
        if (currentMode === 'camera' && cameraFeed && !cameraFeed.classList.contains('hidden')) {
            cameraFeed.classList.add('hidden');
        }
    };
    img.onerror = (error) => {
        console.error("ERROR: Gagal memuat gambar untuk pratinjau:", error);
        showMessage("Gagal menampilkan pratinjau gambar.");
        canvasElement.classList.add('hidden'); // Sembunyikan canvas jika gagal
    };
    img.src = base64Data;
}


// Fungsi untuk memulai stream kamera
async function startCamera() {
    if (isCameraOn) {
        console.log("DEBUG: Kamera sudah menyala.");
        return;
    }

    // Reset UI dan sembunyikan semua pesan
    predictionText.textContent = 'Menunggu gambar...';
    loadingIndicator.classList.add('hidden');
    messageBox.classList.add('hidden'); // Sembunyikan message box jika terbuka
    
    // Sembunyikan canvas yang mungkin menampilkan gambar sebelumnya
    captureCanvas.classList.add('hidden');
    uploadedPreviewCanvas.classList.add('hidden');
    lastCapturedImageBase64 = null; // Hapus gambar yang disimpan

    console.log("DEBUG: Memulai kamera...");
    try {
        // Prefer the rear camera on phones. `ideal` keeps desktop webcams and
        // devices without a rear camera working as a fallback.
        stream = await navigator.mediaDevices.getUserMedia({
            video: {
                facingMode: { ideal: cameraFacingMode }
            }
        });
        cameraFeed.srcObject = stream;
        cameraFeed.classList.remove('hidden'); // Tampilkan video feed
        noCameraMessage.classList.add('hidden'); // Sembunyikan pesan "kamera tidak tersedia"
        
        isCameraOn = true;
        cameraToggleButton.textContent = 'Matikan Kamera'; // Ubah teks tombol
        captureButton.classList.remove('hidden'); // Tampilkan tombol ambil gambar
        retakeButton.classList.add('hidden'); // Sembunyikan tombol ambil ulang (karena sudah live feed)

        cameraFeed.addEventListener('loadeddata', () => {
            // DEBUG: Log dimensi video setelah dimuat
            console.log("DEBUG: Video loadeddata event fired. Dimensions:", cameraFeed.videoWidth, "x", cameraFeed.videoHeight);
            captureCanvas.width = cameraFeed.videoWidth;
            captureCanvas.height = cameraFeed.videoHeight;
        }, { once: true });

    } catch (err) {
        console.error("ERROR: Gagal mengakses kamera:", err);
        cameraFeed.classList.add('hidden');
        noCameraMessage.classList.remove('hidden'); // Tampilkan pesan "kamera tidak tersedia"
        cameraToggleButton.textContent = 'Nyalakan Kamera'; // Kembalikan teks tombol
        captureButton.classList.add('hidden'); // Sembunyikan tombol ambil gambar
        retakeButton.classList.add('hidden'); // Sembunyikan tombol ambil ulang
        isCameraOn = false;
        showMessage('Gagal mengakses kamera. Pastikan Anda memberikan izin akses dan tidak ada aplikasi lain yang menggunakan kamera. Akses kamera hanya berfungsi di localhost atau HTTPS.');
    }
}

// Fungsi untuk menghentikan stream kamera
function stopCamera() {
    if (stream) {
        console.log("DEBUG: Menghentikan stream kamera...");
        stream.getTracks().forEach(track => track.stop());
        cameraFeed.srcObject = null;
        isCameraOn = false;
        cameraToggleButton.textContent = 'Nyalakan Kamera'; // Ubah teks tombol
        cameraFeed.classList.add('hidden'); // Sembunyikan video feed
    }
}

// Fungsi untuk mengelola tombol On/Off Kamera
if (cameraToggleButton) {
    cameraToggleButton.addEventListener('click', () => {
        if (isCameraOn) {
            stopCamera();
            captureButton.classList.add('hidden'); // Sembunyikan tombol ambil
            retakeButton.classList.add('hidden'); // Sembunyikan tombol ambil ulang
            captureCanvas.classList.add('hidden'); // Sembunyikan canvas juga jika kamera dimatikan
        } else {
            startCamera();
        }
    });
}

if (cameraSwitchButton) {
    cameraSwitchButton.addEventListener('click', async () => {
        cameraFacingMode = cameraFacingMode === 'environment' ? 'user' : 'environment';
        if (isCameraOn) {
            stopCamera();
        }
        await startCamera();
    });
}

async function loadImage(dataUrl) {
    return new Promise((resolve, reject) => {
        const image = new Image();
        image.onload = () => resolve(image);
        image.onerror = () => reject(new Error('Gambar tidak dapat dibaca.'));
        image.src = dataUrl;
    });
}

// Jalankan model TensorFlow.js secara langsung di browser.
async function sendImageForPrediction(dataUrl) {
    predictionText.textContent = 'Mengklasifikasi...';
    loadingIndicator.classList.remove('hidden');

    try {
        if (!detectionModel) {
            throw new Error('Model AI belum siap. Tunggu sebentar, lalu coba kembali.');
        }

        const image = await loadImage(dataUrl);
        const canvas = document.createElement('canvas');
        canvas.width = 224;
        canvas.height = 224;
        const context = canvas.getContext('2d', { willReadFrequently: true });
        context.drawImage(image, 0, 0, canvas.width, canvas.height);
        const pixels = context.getImageData(0, 0, canvas.width, canvas.height).data;
        const normalizedPixels = new Float32Array(canvas.width * canvas.height * 3);
        for (let sourceIndex = 0, targetIndex = 0; targetIndex < normalizedPixels.length; sourceIndex += 4, targetIndex += 3) {
            normalizedPixels[targetIndex] = pixels[sourceIndex] / 255;
            normalizedPixels[targetIndex + 1] = pixels[sourceIndex + 1] / 255;
            normalizedPixels[targetIndex + 2] = pixels[sourceIndex + 2] / 255;
        }
        const inputTensor = tf.tensor4d(normalizedPixels, [1, canvas.height, canvas.width, 3]);
        let outputTensor;
        let scores;
        try {
            outputTensor = detectionModel.predict(inputTensor);
            scores = await outputTensor.data();
        } finally {
            inputTensor.dispose();
            if (outputTensor) {
                outputTensor.dispose();
            }
        }

        const predictedClassIndex = scores.indexOf(Math.max(...scores));
        const predictedClass = CLASS_NAMES[predictedClassIndex];
        const confidence = scores[predictedClassIndex];
        predictionText.textContent = `${(confidence * 100).toFixed(2)}% ${predictedClass}`;

    } catch (error) {
        console.error('ERROR: Gagal menjalankan klasifikasi di browser:', error);
        predictionText.textContent = 'Gagal mengklasifikasi.';
        showMessage(`Gagal mengklasifikasi gambar: ${error.message}. Pastikan file model TFLite tersedia di folder models.`);
    } finally {
        loadingIndicator.classList.add('hidden');
    }
}

// Event listener untuk tombol "Ambil Gambar & Klasifikasi" (Mode Kamera)
if (captureButton) {
    captureButton.addEventListener('click', async () => {
        if (!isCameraOn) {
            showMessage("Kamera belum dinyalakan. Silakan nyalakan kamera terlebih dahulu.");
            return;
        }

        console.log("DEBUG: Tombol 'Ambil Gambar' diklik.");
        
        // Pastikan video sudah dimuat dan memiliki dimensi SEBELUM menghentikan stream
        if (cameraFeed.readyState === cameraFeed.HAVE_ENOUGH_DATA) {
            console.log("DEBUG: Camera feed is ready for capture.");

            // Gambar frame video saat ini ke canvas
            contextCapture.drawImage(cameraFeed, 0, 0, captureCanvas.width, captureCanvas.height);
            console.log("DEBUG: Gambar telah digambar ke captureCanvas.");

            stopCamera(); // Sekarang aman untuk menghentikan stream

            const imageData = captureCanvas.toDataURL('image/jpeg', 0.9);
            console.log("DEBUG: Panjang imageData (Base64) dari canvas:", imageData.length);
            lastCapturedImageBase64 = imageData; // Simpan gambar yang diambil
            displayImageOnCanvas(lastCapturedImageBase64, captureCanvas); // Tampilkan di canvas capture
            
            captureButton.classList.add('hidden'); // Sembunyikan tombol ambil gambar
            retakeButton.classList.remove('hidden'); // Tampilkan tombol ambil ulang

            const base64Image = imageData.split("base64,")[1];

            if (!base64Image || base64Image.length < 100) { // Cek apakah base64 terlalu pendek/kosong
                console.error("ERROR: Gambar yang diambil sepertinya kosong atau tidak valid.");
                showMessage("Gagal mengambil gambar. Pastikan kamera menampilkan feed yang benar.");
                loadingIndicator.classList.add('hidden');
                predictionText.textContent = 'Gagal.';
                return;
            }

            sendImageForPrediction(imageData);

        } else {
            console.warn("WARN: Camera feed not ready (readyState:", cameraFeed.readyState, "). Cannot capture.");
            showMessage('Video feed belum siap. Coba lagi.');
            startCamera();
        }
    });
}

// Event listener untuk tombol "Ambil Ulang" (Mode Kamera)
if (retakeButton) {
    retakeButton.addEventListener('click', () => {
        console.log("DEBUG: Tombol 'Ambil Ulang' diklik.");
        startCamera(); // Mulai ulang kamera
        predictionText.textContent = 'Menunggu gambar...'; // Reset teks prediksi
    });
}

// Event listener untuk input file (Mode Unggah)
if (imageUpload) {
    imageUpload.addEventListener('change', (event) => {
        const file = event.target.files[0];
        if (file) {
            const reader = new FileReader();
            reader.onload = (e) => {
                lastCapturedImageBase64 = e.target.result; // Simpan gambar yang diunggah
                displayImageOnCanvas(lastCapturedImageBase64, uploadedPreviewCanvas); // Tampilkan di canvas pratinjau upload
                predictionText.textContent = 'Gambar siap diklasifikasi.';
            };
            reader.readAsDataURL(file); // Baca file sebagai Base64
        } else {
            uploadedPreviewCanvas.classList.add('hidden');
            lastCapturedImageBase64 = null;
            predictionText.textContent = 'Menunggu gambar...';
        }
    });
}

// Event listener untuk tombol "Klasifikasikan Gambar" (Mode Unggah)
if (uploadButton) {
    uploadButton.addEventListener('click', async () => {
        console.log("DEBUG: Tombol 'Klasifikasikan Gambar' diklik (Upload Mode).");
        if (!lastCapturedImageBase64) {
            showMessage("Harap unggah gambar terlebih dahulu.");
            return;
        }
        sendImageForPrediction(lastCapturedImageBase64);
    });
}

// Fungsi untuk beralih mode
function switchMode(mode) {
    console.log("DEBUG: Beralih ke mode:", mode);
    // Sembunyikan semua section terlebih dahulu
    cameraModeSection.classList.add('hidden');
    uploadModeSection.classList.add('hidden');
    predictionText.textContent = 'Menunggu input...'; // Reset teks prediksi
    loadingIndicator.classList.add('hidden');
    lastCapturedImageBase64 = null; // Reset gambar yang disimpan
    captureCanvas.classList.add('hidden'); // Sembunyikan canvas
    uploadedPreviewCanvas.classList.add('hidden'); // Sembunyikan canvas upload
    
    // Pastikan kamera mati saat beralih mode atau saat mode upload dipilih
    stopCamera(); 

    // Reset input file agar pengguna bisa memilih file baru setiap kali
    if (imageUpload) imageUpload.value = '';

    // Atur tombol mode aktif
    toggleCameraModeButton.classList.remove('is-active');
    toggleUploadModeButton.classList.remove('is-active');

    if (mode === 'camera') {
        cameraModeSection.classList.remove('hidden');
        toggleCameraModeButton.classList.add('is-active');
        predictionText.textContent = 'Silakan nyalakan kamera.';
        // Kamera tidak otomatis on, pengguna harus klik tombol
    } else if (mode === 'upload') {
        uploadModeSection.classList.remove('hidden');
        toggleUploadModeButton.classList.add('is-active');
        predictionText.textContent = 'Unggah gambar dari perangkat Anda.';
    }
    currentMode = mode;
}

// Event listener untuk tombol beralih mode
if (toggleCameraModeButton) {
    toggleCameraModeButton.addEventListener('click', () => switchMode('camera'));
}
if (toggleUploadModeButton) {
    toggleUploadModeButton.addEventListener('click', () => switchMode('upload'));
}


// Inisialisasi: Panggil fungsi ini saat halaman dimuat
if (window.location.pathname.includes('prediction.html')) {
    window.addEventListener('load', async () => {
        switchMode('camera');
        predictionText.textContent = 'Memuat model AI...';

        try {
            if (!window.tf || !window.tflite) {
                throw new Error('Library TensorFlow.js/TFLite tidak dapat dimuat dari CDN. Periksa koneksi internet atau blokir CDN pada hosting.');
            }
            tflite.setWasmPath(TFLITE_WASM_PATH);
            await tf.setBackend('cpu');
            await tf.ready();
            const modelResponse = await fetch(MODEL_URL, { cache: 'no-store' });
            if (!modelResponse.ok) {
                throw new Error(`File model tidak ditemukan (HTTP ${modelResponse.status}).`);
            }
            const modelContentType = modelResponse.headers.get('content-type') || '';
            if (modelContentType.includes('text/html')) {
                throw new Error('Hosting mengirim halaman HTML, bukan file TFLite. Pastikan models/klasifikasi_sampah.tflite diunggah.');
            }
            const modelBuffer = await modelResponse.arrayBuffer();
            detectionModel = await tflite.loadTFLiteModel(modelBuffer);
            predictionText.textContent = 'Silakan nyalakan kamera.';
        } catch (error) {
            console.error('ERROR: Gagal memuat model TensorFlow Lite:', error);
            predictionText.textContent = 'Model AI gagal dimuat.';
            showMessage(`Model AI gagal dimuat: ${error.message}. URL model: ${MODEL_URL}`);
        }
    });
}

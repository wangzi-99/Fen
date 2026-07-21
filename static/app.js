let chatHistory = [];
let recognition = null;
let isRecording = false;
let cameraStreams = {1: null, 2: null};

let voiceChatRecognition = null;
let isVoiceChatActive = false;
let isVoiceChatRecording = false;
let speechOutputEnabled = true;
let voiceChatMessages = [];
let cameraDevices = {1: null, 2: null};
let lastTranscript = '';
let interimTranscript = '';
let silenceTimer = null;
let isProcessing = false;
let voiceInputFinalSegments = [];
let voiceInputInterimText = '';
let voiceInputSilenceTimer = null;
let voiceRecognitionRestartTimer = null;
let voiceChatFinalSegments = [];
let voiceChatInterimCandidate = '';
let voiceChatInterimTimer = null;
let voiceMonitor = null;
let lastVoiceNoiseNoticeAt = 0;

let capturedPhotos = [];
let recognitionHistory = [];

const API_TIMEOUT = 30000;
const VOICE_RESTART_DELAY = 350;
const VOICE_INPUT_SILENCE_MS = 1100;
const VOICE_CHAT_SILENCE_MS = 1500;
const VOICE_INTERIM_COMMIT_MS = 1800;
const VOICE_NOISE_WARNING_RMS = 0.065;
const VOICE_CONTEXT_TERMS = [
    '分光计', '望远镜', '平行光管', '载物台', '目镜', '物镜', '叉丝', '狭缝',
    '棱镜', '光栅', '游标', '主尺', '刻度盘', '谱线', '顶角', '偏向角',
    '最小偏向角', '折射率', '衍射角', '光栅常数', '波长', '读数', '调平'
];
const VOICE_TEXT_REPLACEMENTS = [
    [/分光机|分光基|分光剂|分工计|分光记/g, '分光计'],
    [/望远境|望远近|望远景/g, '望远镜'],
    [/平行光馆|平行光罐|平行光感|平行管/g, '平行光管'],
    [/再物台|在物台|载物抬|物座|物坐/g, '载物台'],
    [/木镜/g, '目镜'],
    [/勿镜/g, '物镜'],
    [/叉丝|差丝|插丝|叉十/g, '叉丝'],
    [/霞缝|下缝|夹缝/g, '狭缝'],
    [/游标|油标|由标/g, '游标'],
    [/左标/g, '左游标'],
    [/右标/g, '右游标'],
    [/主尺度|主吃|主尺子/g, '主尺'],
    [/科度盘|刻度版/g, '刻度盘'],
    [/光山|光删|光珊/g, '光栅'],
    [/光栅常熟|光栅常书|光栅长数/g, '光栅常数'],
    [/普线|谱现|谱限/g, '谱线'],
    [/顶脚/g, '顶角'],
    [/偏向脚|偏像角/g, '偏向角'],
    [/最小偏像角|最小偏向脚/g, '最小偏向角'],
    [/折射绿|折射律/g, '折射率'],
    [/演射角|衍射脚/g, '衍射角'],
    [/波常/g, '波长'],
    [/条平|调凭/g, '调平'],
    [/度数/g, '读数']
];

function fetchWithTimeout(url, options = {}, timeout = API_TIMEOUT) {
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), timeout);
    
    return fetch(url, {
        ...options,
        signal: controller.signal
    }).finally(() => clearTimeout(timeoutId));
}

function getCameraDisplayName(cameraId) {
    if (cameraId === '导入' || cameraId === 'upload') {
        return '📁 本地导入';
    }
    const cameraNames = {
        1: '📍 表盘右',
        2: '📍 表盘左'
    };
    return cameraNames[cameraId] || `摄像头 ${cameraId}`;
}

function getRecognitionType(cameraId) {
    if (cameraId === 1 || cameraId === '1') return 'camera_1';
    if (cameraId === 2 || cameraId === '2') return 'camera_2';
    if (cameraId === '导入' || cameraId === 'upload') return 'upload';
    return 'default';
}

function initHistoryFromStorage() {
    if (typeof HISTORY_STORAGE !== 'undefined') {
        const storedChat = HISTORY_STORAGE.getChatHistory();
        const storedRecognition = HISTORY_STORAGE.getRecognitionHistory();
        const storedPhotos = HISTORY_STORAGE.getCapturedPhotos();
        
        chatHistory = Array.isArray(storedChat) ? storedChat : [];
        recognitionHistory = Array.isArray(storedRecognition) ? storedRecognition : [];
        capturedPhotos = Array.isArray(storedPhotos) ? storedPhotos : [];
        
        updatePhotoDrawer();
        updatePhotoCountBadge();
    }
}

function createHistoryImageFromCanvas(sourceCanvas, maxWidth = 720, maxHeight = 540, quality = 0.72) {
    if (!sourceCanvas || !sourceCanvas.width || !sourceCanvas.height) {
        return '';
    }

    const scale = Math.min(1, maxWidth / sourceCanvas.width, maxHeight / sourceCanvas.height);
    const width = Math.max(1, Math.round(sourceCanvas.width * scale));
    const height = Math.max(1, Math.round(sourceCanvas.height * scale));
    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(sourceCanvas, 0, 0, width, height);
    return canvas.toDataURL('image/jpeg', quality);
}

function createHistoryImageFromDataUrl(imageData, callback) {
    if (!imageData || typeof callback !== 'function') {
        if (typeof callback === 'function') callback('');
        return;
    }

    const image = new Image();
    image.onload = function() {
        const canvas = document.createElement('canvas');
        canvas.width = image.naturalWidth || image.width;
        canvas.height = image.naturalHeight || image.height;
        const ctx = canvas.getContext('2d');
        ctx.drawImage(image, 0, 0);
        callback(createHistoryImageFromCanvas(canvas));
    };
    image.onerror = function() {
        callback('');
    };
    image.src = imageData;
}

function getSpeechRecognitionConstructor() {
    return window.SpeechRecognition || window.webkitSpeechRecognition || null;
}

function configureSpeechRecognition(instance) {
    instance.continuous = true;
    instance.interimResults = true;
    instance.lang = 'zh-CN';
    instance.maxAlternatives = 5;

    try {
        if ('phrases' in instance) {
            instance.phrases = VOICE_CONTEXT_TERMS.map(term => ({ phrase: term, boost: 8 }));
        }
    } catch (error) {
        console.warn('语音识别术语提示不可用:', error);
    }
}

function normalizeVoiceText(text) {
    let normalized = (text || '')
        .replace(/\s+/g, '')
        .replace(/[，。！？；：,.!?;:]+$/g, '')
        .trim();

    for (const [pattern, replacement] of VOICE_TEXT_REPLACEMENTS) {
        normalized = normalized.replace(pattern, replacement);
    }

    return normalized;
}

async function normalizeVoiceTextByServer(text) {
    const normalized = normalizeVoiceText(text);
    if (!normalized) {
        return '';
    }

    try {
        const response = await fetchWithTimeout('/normalize_voice_text', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ text: normalized })
        }, 5000);
        const result = await response.json();
        return result.success ? result.text : normalized;
    } catch (error) {
        return normalized;
    }
}

function chooseBestSpeechAlternative(result) {
    let best = result[0];
    for (let i = 1; i < result.length; i++) {
        const candidate = result[i];
        const currentText = normalizeVoiceText(best.transcript || '');
        const candidateText = normalizeVoiceText(candidate.transcript || '');
        const currentScore = (best.confidence || 0) + scoreVoiceDomainText(currentText);
        const candidateScore = (candidate.confidence || 0) + scoreVoiceDomainText(candidateText);
        if (candidateScore > currentScore) {
            best = candidate;
        }
    }
    return best;
}

function scoreVoiceDomainText(text) {
    return VOICE_CONTEXT_TERMS.reduce((score, term) => {
        return text.includes(term) ? score + 0.12 : score;
    }, 0);
}

function mergeVoiceSegments(segments, interim = '') {
    const merged = [...segments, interim]
        .map(normalizeVoiceText)
        .filter(Boolean)
        .join('');
    return normalizeVoiceText(merged);
}

function stopVoiceMonitor() {
    if (!voiceMonitor) {
        return;
    }

    try {
        voiceMonitor.stream.getTracks().forEach(track => track.stop());
        voiceMonitor.audioContext.close();
    } catch (error) {
        console.warn('停止麦克风监测失败:', error);
    }

    voiceMonitor = null;
}

async function startVoiceMonitor(onNoiseWarning) {
    stopVoiceMonitor();

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia || !window.AudioContext) {
        return;
    }

    try {
        const stream = await navigator.mediaDevices.getUserMedia({
            audio: {
                echoCancellation: true,
                noiseSuppression: true,
                autoGainControl: true,
                channelCount: 1
            }
        });
        const audioContext = new AudioContext();
        const source = audioContext.createMediaStreamSource(stream);
        const analyser = audioContext.createAnalyser();
        analyser.fftSize = 1024;
        source.connect(analyser);

        const data = new Uint8Array(analyser.fftSize);
        voiceMonitor = { stream, audioContext, analyser, data, active: true };

        function sampleNoise() {
            if (!voiceMonitor || !voiceMonitor.active) {
                return;
            }

            analyser.getByteTimeDomainData(data);
            let sum = 0;
            for (let i = 0; i < data.length; i++) {
                const value = (data[i] - 128) / 128;
                sum += value * value;
            }

            const rms = Math.sqrt(sum / data.length);
            if (rms > VOICE_NOISE_WARNING_RMS && Date.now() - lastVoiceNoiseNoticeAt > 5000) {
                lastVoiceNoiseNoticeAt = Date.now();
                onNoiseWarning(rms);
            }

            requestAnimationFrame(sampleNoise);
        }

        sampleNoise();
    } catch (error) {
        console.warn('麦克风噪声监测不可用:', error);
    }
}

function initVoiceRecognition() {
    const SpeechRecognition = getSpeechRecognitionConstructor();
    if (SpeechRecognition) {
        recognition = new SpeechRecognition();
        configureSpeechRecognition(recognition);
        
        recognition.onresult = function(event) {
            let finalText = '';
            let interimText = '';

            for (let i = event.resultIndex; i < event.results.length; i++) {
                const best = chooseBestSpeechAlternative(event.results[i]);
                const text = normalizeVoiceText(best.transcript || '');

                if (!text) {
                    continue;
                }

                if (event.results[i].isFinal || (best.confidence && best.confidence >= 0.62)) {
                    finalText += text;
                } else {
                    interimText += text;
                }
            }

            if (finalText) {
                voiceInputFinalSegments.push(finalText);
                voiceInputInterimText = '';
            } else {
                voiceInputInterimText = interimText;
            }

            const mergedText = mergeVoiceSegments(voiceInputFinalSegments, voiceInputInterimText);
            document.getElementById('questionInput').value = mergedText;

            if (voiceInputSilenceTimer) {
                clearTimeout(voiceInputSilenceTimer);
            }
            voiceInputSilenceTimer = setTimeout(async () => {
                const currentText = mergeVoiceSegments(voiceInputFinalSegments, voiceInputInterimText);
                const normalized = await normalizeVoiceTextByServer(currentText);
                if (normalized) {
                    document.getElementById('questionInput').value = normalized;
                    showVoiceStatus('已识别: ' + normalized);
                }
            }, VOICE_INPUT_SILENCE_MS);
        };
        
        recognition.onerror = function(event) {
            console.error('语音识别错误:', event.error);
            if (event.error === 'no-speech') {
                showVoiceStatus('未检测到清晰语音，请靠近麦克风重试');
                return;
            }
            if (event.error === 'aborted') {
                return;
            }
            stopRecording();
            showVoiceStatus('语音识别出错: ' + event.error);
            setTimeout(hideVoiceStatus, 3000);
        };
        
        recognition.onend = function() {
            if (isRecording) {
                clearTimeout(voiceRecognitionRestartTimer);
                voiceRecognitionRestartTimer = setTimeout(() => {
                    try {
                        recognition.start();
                    } catch (error) {
                        console.warn('重启语音输入失败:', error);
                    }
                }, VOICE_RESTART_DELAY);
            }
        };
    } else {
        document.getElementById('voiceBtn').style.opacity = '0.5';
        document.getElementById('voiceBtn').title = '您的浏览器不支持语音识别';
        document.getElementById('voiceBtn').onclick = function() {
            alert('您的浏览器不支持语音识别功能，请使用 Chrome 或 Edge 浏览器');
        };
    }
}

function toggleVoiceRecognition() {
    if (!recognition) {
        initVoiceRecognition();
        if (!recognition) return;
    }
    
    if (isRecording) {
        stopRecording();
    } else {
        startRecording();
    }
}

function startRecording() {
    isRecording = true;
    voiceInputFinalSegments = [];
    voiceInputInterimText = '';
    clearTimeout(voiceInputSilenceTimer);
    const voiceBtn = document.getElementById('voiceBtn');
    voiceBtn.classList.add('recording');
    voiceBtn.innerHTML = '⏹️';
    
    showVoiceStatus('正在校准实验室背景噪声...');
    startVoiceMonitor(() => {
        showVoiceStatus('环境噪声较高，请靠近麦克风并提高音量');
    });
    
    setTimeout(() => {
        showVoiceStatus('正在倾听，请说话...');
        try {
            recognition.start();
        } catch (error) {
            console.warn('启动语音输入失败:', error);
        }
    }, 350);
}

async function stopRecording() {
    isRecording = false;
    clearTimeout(voiceRecognitionRestartTimer);
    clearTimeout(voiceInputSilenceTimer);
    const voiceBtn = document.getElementById('voiceBtn');
    voiceBtn.classList.remove('recording');
    voiceBtn.innerHTML = '🎤';
    
    if (recognition) {
        recognition.stop();
    }

    stopVoiceMonitor();

    const currentText = mergeVoiceSegments(voiceInputFinalSegments, voiceInputInterimText);
    const normalized = await normalizeVoiceTextByServer(currentText);
    if (normalized) {
        document.getElementById('questionInput').value = normalized;
    }
    
    showVoiceStatus(normalized ? '语音输入已完成' : '未识别到有效语音');
    setTimeout(hideVoiceStatus, 2000);
}

function showVoiceStatus(text) {
    const status = document.getElementById('voiceStatus');
    const statusText = document.getElementById('voiceStatusText');
    statusText.textContent = text;
    status.classList.add('active');
}

function hideVoiceStatus() {
    const status = document.getElementById('voiceStatus');
    status.classList.remove('active');
}

async function toggleCamera(cameraId) {
    const preview = document.getElementById(`cameraPreview${cameraId}`);
    const toggleBtn = document.getElementById(`camera${cameraId}Toggle`);
    
    if (cameraStreams[cameraId]) {
        cameraStreams[cameraId].getTracks().forEach(track => track.stop());
        cameraStreams[cameraId] = null;
        toggleBtn.textContent = '开启';
        toggleBtn.classList.remove('active');
        
        preview.innerHTML = `
            <div class="placeholder">
                <div class="icon">📷</div>
                <div>点击开启</div>
            </div>
        `;
        return;
    }
    
    try {
        const constraints = {
            video: {
                deviceId: cameraDevices[cameraId] ? {exact: cameraDevices[cameraId].deviceId} : undefined,
                facingMode: cameraDevices[cameraId] ? undefined : 'environment',
                width: { ideal: 1920, min: 1280 },
                height: { ideal: 1080, min: 720 }
            }
        };
        
        const stream = await navigator.mediaDevices.getUserMedia(constraints);
        cameraStreams[cameraId] = stream;
        
        const video = document.createElement('video');
        video.srcObject = stream;
        video.autoplay = true;
        video.playsInline = true;
        
        preview.innerHTML = '';
        preview.appendChild(video);
        
        toggleBtn.textContent = '关闭';
        toggleBtn.classList.add('active');
        
        setTimeout(() => {
            populateCameraSelects();
        }, 500);
    } catch (error) {
        alert(`无法开启摄像头 ${cameraId}: ${error.message}`);
    }
}

async function switchCamera(cameraId) {
    try {
        const devices = await navigator.mediaDevices.enumerateDevices();
        const videoDevices = devices.filter(d => d.kind === 'videoinput');
        
        if (videoDevices.length === 0) {
            alert('没有检测到摄像头设备');
            return;
        }
        
        if (videoDevices.length < 2) {
            alert('当前设备只有一个摄像头，无法切换');
            return;
        }
        
        const currentDeviceId = cameraDevices[cameraId]?.deviceId || null;
        let currentIndex = videoDevices.findIndex(d => d.deviceId === currentDeviceId);
        
        if (currentIndex === -1) {
            currentIndex = 0;
        }
        
        const nextIndex = (currentIndex + 1) % videoDevices.length;
        const nextDevice = videoDevices[nextIndex];
        cameraDevices[cameraId] = nextDevice;
        
        if (cameraStreams[cameraId]) {
            cameraStreams[cameraId].getTracks().forEach(track => track.stop());
        }
        
        const constraints = {
            video: {
                deviceId: {exact: nextDevice.deviceId},
                width: { ideal: 1920, min: 1280 },
                height: { ideal: 1080, min: 720 }
            }
        };
        
        const stream = await navigator.mediaDevices.getUserMedia(constraints);
        cameraStreams[cameraId] = stream;
        
        const preview = document.getElementById(`cameraPreview${cameraId}`);
        const video = preview.querySelector('video');
        if (video) {
            video.srcObject = stream;
        }
        
        const deviceName = nextDevice.label || `摄像头 ${nextIndex + 1}`;
        console.log(`摄像头 ${cameraId} 已切换到: ${deviceName}`);
        
        setTimeout(() => {
            populateCameraSelects();
        }, 500);
        
    } catch (error) {
        console.error('切换摄像头错误:', error);
        alert(`切换摄像头失败: ${error.message || '无法启动视频源'}`);
    }
}

async function selectCamera(cameraId) {
    const select = document.getElementById(`cameraSelect${cameraId}`);
    const selectedDeviceId = select.value;
    
    if (!selectedDeviceId) {
        return;
    }
    
    try {
        const devices = await navigator.mediaDevices.enumerateDevices();
        const selectedDevice = devices.find(d => d.deviceId === selectedDeviceId);
        
        if (!selectedDevice) {
            alert('未找到选定的摄像头设备');
            return;
        }
        
        cameraDevices[cameraId] = selectedDevice;
        
        if (cameraStreams[cameraId]) {
            cameraStreams[cameraId].getTracks().forEach(track => track.stop());
        }
        
        const constraints = {
            video: {
                deviceId: {exact: selectedDevice.deviceId},
                width: { ideal: 1920, min: 1280 },
                height: { ideal: 1080, min: 720 }
            }
        };
        
        const stream = await navigator.mediaDevices.getUserMedia(constraints);
        cameraStreams[cameraId] = stream;
        
        const preview = document.getElementById(`cameraPreview${cameraId}`);
        const video = preview.querySelector('video');
        if (video) {
            video.srcObject = stream;
        }
        
        const toggleBtn = document.getElementById(`camera${cameraId}Toggle`);
        if (toggleBtn) {
            toggleBtn.textContent = '关闭';
            toggleBtn.classList.add('active');
        }
        
        console.log(`摄像头 ${cameraId} 已选择: ${selectedDevice.label || selectedDevice.deviceId}`);
        
        setTimeout(() => {
            populateCameraSelects();
        }, 500);
        
    } catch (error) {
        alert(`选择摄像头失败: ${error.message || '无法启动视频源'}`);
    }
}

async function populateCameraSelects() {
    try {
        const devices = await navigator.mediaDevices.enumerateDevices();
        const videoDevices = devices.filter(d => d.kind === 'videoinput');
        
        for (let i = 1; i <= 2; i++) {
            const select = document.getElementById(`cameraSelect${i}`);
            if (!select) continue;
            
            select.innerHTML = '<option value="">选择摄像头</option>';
            
            videoDevices.forEach((device, index) => {
                const option = document.createElement('option');
                option.value = device.deviceId;
                option.textContent = device.label || `摄像头 ${index + 1}`;
                select.appendChild(option);
            });
            
            if (cameraDevices[i]?.deviceId) {
                select.value = cameraDevices[i].deviceId;
            }
        }
        
    } catch (error) {
        console.error('获取摄像头列表失败:', error);
    }
}

async function captureImage(cameraId) {
    if (!cameraStreams[cameraId]) {
        alert('请先开启摄像头');
        return;
    }
    
    const preview = document.getElementById(`cameraPreview${cameraId}`);
    const video = preview.querySelector('video');
    
    if (!video) return;
    
    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(video, 0, 0);
    
    const imageData = canvas.toDataURL('image/png');
    const historyImageData = createHistoryImageFromCanvas(canvas);
    
    addCapturedPhoto(imageData, cameraId, historyImageData);
    
    try {
        const response = await fetch('/save_camera_image', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                image: imageData,
                camera_id: cameraId
            })
        });
        
        const result = await response.json();
        
        if (result.success) {
            alert(`图片已保存到:\n${result.filepath}`);
        } else {
            alert(`保存失败: ${result.message}`);
        }
    } catch (error) {
        alert('保存图片时发生错误');
    }
}

async function captureAndRecognize(cameraId) {
    if (!cameraStreams[cameraId]) {
        alert('请先开启摄像头');
        return;
    }
    
    const preview = document.getElementById(`cameraPreview${cameraId}`);
    const video = preview.querySelector('video');
    
    if (!video) return;
    
    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(video, 0, 0);
    
    const imageData = canvas.toDataURL('image/png');
    const historyImageData = createHistoryImageFromCanvas(canvas);
    
    addCapturedPhoto(imageData, cameraId, historyImageData);
    
    try {
        const response = await fetchWithTimeout('/recognize_image', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                image: imageData,
                type: getRecognitionType(cameraId),
                camera_id: cameraId
            })
        });
        
        const result = await response.json();
        
        if (result.success) {
                    displayRecognitionResults(result, cameraId, imageData, false, historyImageData);
        } else {
            const errorTitle = getErrorTitle(result.message);
            const errorSuggestion = getErrorSuggestion(result.message);
            showRecognitionError(errorTitle, result.message, errorSuggestion, result);
        }
    } catch (error) {
        if (error.name === 'AbortError') {
            showRecognitionError('请求超时', '服务器响应超时，请稍后重试', '请检查网络连接或联系技术支持');
        } else {
            showRecognitionError('网络错误', '无法连接到服务器，请检查网络连接', '请稍后重试，或联系技术支持');
        }
    }
}

function getErrorTitle(message) {
    if (message.includes('主尺') && message.includes('未检测到')) {
        return '主尺识别失败';
    }
    if (message.includes('刻度线')) {
        return '刻度线检测失败';
    }
    if (message.includes('分辨率')) {
        return '图片质量问题';
    }
    if (message.includes('不支持')) {
        return '格式错误';
    }
    return '识别失败';
}

function getErrorSuggestion(message) {
    if (message.includes('分辨率') || message.includes('分辨率不足')) {
        return '请使用1920x1080分辨率的摄像头，确保图片清晰完整';
    }
    if (message.includes('主尺') && message.includes('未检测到')) {
        return '请确保分光计刻度清晰可见，光线充足，避免反光干扰';
    }
    if (message.includes('主尺刻度线')) {
        return '请调整摄像头角度，确保主尺刻度线清晰';
    }
    if (message.includes('游标尺刻度线')) {
        return '请调整摄像头角度，确保游标尺刻度线清晰';
    }
    if (message.includes('不支持')) {
        return '请使用PNG、JPG等标准图片格式';
    }
    return '请调整摄像头角度或光线条件后重试';
}

function addCapturedPhoto(imageData, cameraId, storageImageData = '') {
    const photo = {
        id: Date.now(),
        data: imageData,
        cameraId: cameraId,
        timestamp: new Date().toLocaleTimeString('zh-CN')
    };
    
    const exists = capturedPhotos.some(p => p.data === imageData);
    if (!exists) {
        capturedPhotos.push(photo);
        
        if (typeof HISTORY_STORAGE !== 'undefined') {
            HISTORY_STORAGE.addCapturedPhoto({
                ...photo,
                data: storageImageData || imageData
            });
        }
    }
    
    updatePhotoDrawer();
    updatePhotoCountBadge();
}

function updatePhotoDrawer() {
    const container = document.getElementById('drawerPhotoList');
    
    if (capturedPhotos.length === 0) {
        container.innerHTML = `
            <div class="drawer-empty-state">
                <div class="icon">📷</div>
                <p>暂无照片<br>点击摄像头识别或导入图片</p>
            </div>
        `;
        return;
    }
    
    container.innerHTML = capturedPhotos.map((photo, index) => `
        <div class="drawer-photo-item" onclick="previewPhoto(${photo.id})">
            <img src="${photo.data}" alt="照片 ${index + 1}">
            <span class="camera-badge">${getCameraDisplayName(photo.cameraId)}</span>
            <button class="remove-photo" onclick="event.stopPropagation(); removePhoto(${photo.id})">×</button>
        </div>
    `).join('');
}

function updatePhotoCountBadge() {
    const badge = document.getElementById('photoCountBadge');
    const btn = document.getElementById('photoDrawerBtn');
    
    badge.textContent = capturedPhotos.length;
    
    if (capturedPhotos.length > 0) {
        btn.classList.add('has-photos');
    } else {
        btn.classList.remove('has-photos');
    }
}

function removePhoto(photoId) {
    capturedPhotos = capturedPhotos.filter(p => p.id !== photoId);
    if (typeof HISTORY_STORAGE !== 'undefined') {
        HISTORY_STORAGE.removeCapturedPhoto(photoId);
    }
    updatePhotoDrawer();
    updatePhotoCountBadge();
}

function togglePhotoDrawer() {
    const overlay = document.getElementById('photoDrawerOverlay');
    const drawer = document.getElementById('photoDrawer');
    
    if (drawer.classList.contains('open')) {
        closePhotoDrawer();
    } else {
        openPhotoDrawer();
    }
}

function openPhotoDrawer() {
    const overlay = document.getElementById('photoDrawerOverlay');
    const drawer = document.getElementById('photoDrawer');
    
    overlay.classList.add('active');
    drawer.classList.add('open');
    document.body.style.overflow = 'hidden';
}

function closePhotoDrawer() {
    const overlay = document.getElementById('photoDrawerOverlay');
    const drawer = document.getElementById('photoDrawer');
    
    overlay.classList.remove('active');
    drawer.classList.remove('open');
    document.body.style.overflow = '';
}

function previewPhoto(photoId) {
    const photo = capturedPhotos.find(p => p.id === photoId);
    if (!photo) return;
    
    const modal = document.createElement('div');
    modal.className = 'modal-overlay active';
    modal.onclick = function() {
        document.body.removeChild(modal);
        document.body.style.overflow = '';
    };
    
    modal.innerHTML = `
        <div class="modal" style="max-width: 90vw; max-height: 90vh; padding: 0;" onclick="event.stopPropagation()">
            <div class="modal-header">
                <h3>照片预览</h3>
                <button class="btn-close-modal" onclick="document.body.removeChild(modal); document.body.style.overflow = '';">×</button>
            </div>
            <div class="modal-content" style="padding: 0; display: flex; justify-content: center; align-items: center;">
                <img src="${photo.data}" style="max-width: 100%; max-height: calc(80vh - 100px); object-fit: contain;" alt="照片预览">
            </div>
        </div>
    `;
    
    document.body.style.overflow = 'hidden';
    document.body.appendChild(modal);
}

function initDropZone() {
    const dropZone = document.getElementById('dropZone');
    const dropZoneFile = document.getElementById('dropZoneFile');
    
    dropZone.addEventListener('dragover', function(e) {
        e.preventDefault();
        e.stopPropagation();
        dropZone.classList.add('dragover');
    });
    
    dropZone.addEventListener('dragleave', function(e) {
        e.preventDefault();
        e.stopPropagation();
        dropZone.classList.remove('dragover');
    });
    
    dropZone.addEventListener('drop', function(e) {
        e.preventDefault();
        e.stopPropagation();
        dropZone.classList.remove('dragover');
        
        const files = e.dataTransfer.files;
        if (files && files.length > 0) {
            processDroppedFiles(files);
        }
    });
    
    dropZoneFile.addEventListener('change', function(e) {
        const files = e.target.files;
        if (files && files.length > 0) {
            processDroppedFiles(files);
        }
        e.target.value = '';
    });
}

function resetDropZone() {
    const dropZone = document.getElementById('dropZone');
    dropZone.innerHTML = `
        <div class="drop-icon">🖼️</div>
        <div class="drop-text">拖放图片到此处进行识别</div>
        <div class="drop-hint">或点击选择图片文件</div>
        <input type="file" id="dropZoneFile" accept="image/*" multiple style="display: none;">
    `;
    dropZone.classList.remove('has-image', 'dragover');
    
    const dropZoneFile = document.getElementById('dropZoneFile');
    dropZoneFile.addEventListener('change', function(e) {
        const files = e.target.files;
        if (files && files.length > 0) {
            processDroppedFiles(files);
        }
        e.target.value = '';
    });
    
    dropZone.onclick = function() {
        document.getElementById('dropZoneFile').click();
    };
    
    document.getElementById('btnClearDropzone').style.display = 'none';
    updateRecognitionHistoryUI();
}

function processDroppedFiles(files) {
    const dropZone = document.getElementById('dropZone');
    
    for (let i = 0; i < files.length; i++) {
        const file = files[i];
        
        if (!file.type.startsWith('image/')) {
            continue;
        }
        
        const reader = new FileReader();
        
        reader.onload = function(event) {
            const imageData = event.target.result;
            createHistoryImageFromDataUrl(imageData, function(historyImageData) {
            
            const exists = capturedPhotos.some(p => p.data === imageData);
            if (!exists) {
                const photo = {
                    id: Date.now() + i,
                    data: imageData,
                    cameraId: '导入',
                    timestamp: new Date().toLocaleTimeString('zh-CN')
                };
                capturedPhotos.push(photo);
                
                if (typeof HISTORY_STORAGE !== 'undefined') {
                    HISTORY_STORAGE.addCapturedPhoto({
                        ...photo,
                        data: historyImageData || imageData
                    });
                }
            }
            
            updatePhotoDrawer();
            updatePhotoCountBadge();
            
            document.getElementById('btnClearDropzone').style.display = 'inline-flex';
            
            dropZone.innerHTML = `
                <img src="${imageData}" class="dropped-image-preview" alt="拖放的图片">
                <div class="drop-text">图片已加载，正在识别...</div>
            `;
            dropZone.classList.add('has-image');
            
            fetchWithTimeout('/recognize_image', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({
                    image: imageData,
                    type: getRecognitionType('upload'),
                    camera_id: 'upload'
                })
            })
            .then(response => response.json())
            .then(result => {
                if (result.success) {
                    displayRecognitionResults(result, '导入', imageData, false, historyImageData);
                    dropZone.innerHTML = `
                        <img src="${imageData}" class="dropped-image-preview" alt="拖放的图片">
                        <div class="drop-text">识别完成，拖放新图片继续识别</div>
                    `;
                    dropZone.onclick = function() {
                        document.getElementById('dropZoneFile').click();
                    };
                } else {
                    const errorTitle = getErrorTitle(result.message);
                    const errorSuggestion = getErrorSuggestion(result.message);
                    showRecognitionError(errorTitle, result.message, errorSuggestion, result);
                    resetDropZone();
                }
            })
            .catch(error => {
                if (error.name === 'AbortError') {
                    showRecognitionError('请求超时', '服务器响应超时，请稍后重试', '请检查网络连接或联系技术支持');
                } else {
                    showRecognitionError('网络错误', '无法连接到服务器，请检查网络连接', '请稍后重试，或联系技术支持');
                }
                resetDropZone();
            });
            });
        };
        
        reader.readAsDataURL(file);
    }
}

function showRecognitionError(title, message, suggestion) {
    alert(`❌ ${title}\n\n${message}\n\n💡 ${suggestion}`);
}

function displayRecognitionResults(result, cameraId, imageData, fromHistory = false, storageImageData = '') {
    if (!fromHistory) {
        saveRecognitionToHistory(result, cameraId, storageImageData || imageData);
    }
    
    openComparisonModal(result, cameraId, imageData);
}

function openComparisonModal(result, cameraId, imageData) {
    const modal = document.getElementById('comparisonModal');
    const cameraContent = document.getElementById('cameraDataContent');
    const manualContent = document.getElementById('manualDataContent');
    const resultDiv = document.getElementById('comparisonResult');
    const photoPreview = document.getElementById('photoPreview');
    
    resultDiv.style.display = 'none';
    
    if (imageData && photoPreview) {
        photoPreview.innerHTML = `
            <img src="${imageData}" alt="识别照片" class="preview-image">
        `;
        photoPreview.style.display = 'block';
    } else if (photoPreview) {
        photoPreview.style.display = 'none';
    }
    
    let cameraHtml = '';
    if (!result.results || result.results.length === 0) {
        cameraHtml = `
            <div class="empty-state">
                <div class="icon">🔍</div>
                <p>未检测到任何数据</p>
            </div>
        `;
    } else {
        result.results.forEach((item, index) => {
            cameraHtml += `
                <div class="data-row">
                    <span class="data-label">${item.label}</span>
                    <span class="data-value camera" id="cameraValue_${index}">${item.value}</span>
                </div>
            `;
        });
        
        if (result.confidence) {
            cameraHtml += `
                <div class="data-row">
                    <span class="data-label">总体置信度</span>
                    <span class="data-value camera">${(result.confidence * 100).toFixed(1)}%</span>
                </div>
            `;
        }
    }
    
    const manualFields = ['最终读数', '主尺度数', '主尺半度', '游标读数'];
    let manualHtml = '';
    if (!result.results || result.results.length === 0) {
        manualHtml = `
            <div class="empty-state">
                <div class="icon">📝</div>
                <p>无可填写数据</p>
            </div>
        `;
    } else {
        result.results.forEach((item, index) => {
            if (!manualFields.includes(item.label)) {
                return;
            }
            
            const savedValue = result.manualValues?.[item.label] || '';
            
            if (item.label === '最终读数') {
                const cameraValue = item.value;
                const [deg, min] = cameraValue.replace(/[°′]/g, ' ').trim().split(/\s+/);
                manualHtml += `
                    <div class="data-row">
                        <span class="data-label">${item.label}</span>
                        <div style="display: flex; align-items: center; gap: 4px;">
                            <input type="text" class="data-input" id="manualInput_deg_${index}" placeholder="度" value="${savedValue.includes('°') ? savedValue.split('°')[0] : ''}" style="width: 60px;">
                            <span style="font-size: 14px; color: #64748b;">°</span>
                            <input type="text" class="data-input" id="manualInput_min_${index}" placeholder="分" value="${savedValue.includes('°') ? savedValue.split('°')[1]?.replace("′", "").trim() || '' : ''}" style="width: 60px;">
                            <span style="font-size: 14px; color: #64748b;">′</span>
                        </div>
                    </div>
                `;
            } else {
                let unit = '';
                if (item.label === '主尺度数') unit = '°';
                else if (item.label === '主尺半度') unit = '′';
                else if (item.label === '游标读数') unit = '′';
                
                manualHtml += `
                    <div class="data-row">
                        <span class="data-label">${item.label}</span>
                        <div style="display: flex; align-items: center; gap: 4px;">
                            <input type="text" class="data-input" id="manualInput_${index}" placeholder="输入数值" value="${savedValue}">
                            <span style="font-size: 14px; color: #64748b;">${unit}</span>
                        </div>
                    </div>
                `;
            }
        });
    }
    
    cameraContent.innerHTML = cameraHtml;
    manualContent.innerHTML = manualHtml;
    
    modal.classList.add('active');
    document.body.style.overflow = 'hidden';
    
    window.currentRecognitionResult = result;
    window.currentCameraId = cameraId;
}

function closeComparisonModal() {
    const modal = document.getElementById('comparisonModal');
    modal.classList.remove('active');
    document.body.style.overflow = '';
    window.currentRecognitionResult = null;
}

function saveComparisonData() {
    if (!window.currentRecognitionResult) return;
    
    const result = window.currentRecognitionResult;
    
    if (!result.manualValues) {
        result.manualValues = {};
    }
    
    const manualFields = ['最终读数', '主尺度数', '主尺半度', '游标读数'];
    
    if (result.results && result.results.length > 0) {
        result.results.forEach((item, index) => {
            if (!manualFields.includes(item.label)) {
                return;
            }
            
            if (item.label === '最终读数') {
                const degInput = document.getElementById(`manualInput_deg_${index}`);
                const minInput = document.getElementById(`manualInput_min_${index}`);
                const degValue = degInput ? degInput.value.trim() : '';
                const minValue = minInput ? minInput.value.trim() : '';
                result.manualValues[item.label] = degValue && minValue ? `${degValue}°${minValue}′` : '';
            } else {
                const input = document.getElementById(`manualInput_${index}`);
                result.manualValues[item.label] = input ? input.value.trim() : '';
            }
        });
    }
    
    const historyIndex = recognitionHistory.findIndex(h => h.result === result);
    if (historyIndex !== -1) {
        recognitionHistory[historyIndex].result = result;
        updateRecognitionHistoryUI();
    }
    
    alert('数据已保存！');
}

function calculateDifference() {
    if (!window.currentRecognitionResult) return;
    
    const result = window.currentRecognitionResult;
    
    let cameraFinalReading = null;
    let manualFinalReading = null;
    
    const manualFields = ['最终读数', '主尺度数', '主尺半度', '游标读数'];
    
    if (result.results && result.results.length > 0) {
        result.results.forEach((item, index) => {
            if (item.label === '最终读数') {
                cameraFinalReading = parseAngle(item.value);
                
                const degInput = document.getElementById(`manualInput_deg_${index}`);
                const minInput = document.getElementById(`manualInput_min_${index}`);
                const degValue = degInput ? parseFloat(degInput.value.trim()) : NaN;
                const minValue = minInput ? parseFloat(minInput.value.trim()) : NaN;
                
                if (!isNaN(degValue) && !isNaN(minValue)) {
                    manualFinalReading = degValue * 60 + minValue;
                }
            }
        });
    }
    
    const resultDiv = document.getElementById('comparisonResult');
    const differenceContent = document.getElementById('differenceResult');
    
    if (cameraFinalReading === null || manualFinalReading === null || isNaN(manualFinalReading)) {
        differenceContent.innerHTML = '<p style="text-align: center;">请填写完整的最终读数（度和分）</p>';
        resultDiv.style.display = 'block';
        return;
    }
    
    const diff = Math.abs(manualFinalReading - cameraFinalReading);
    const isAccurate = diff <= 1;
    
    let html = `
        <div style="text-align: center; padding: 10px;">
            <div style="font-size: 24px; margin-bottom: 12px;">
                ${isAccurate ? '✅' : '❌'}
            </div>
            <div style="font-weight: 600; font-size: 16px; margin-bottom: 8px;">
                ${isAccurate ? '测量准确' : '测量不准确'}
            </div>
            <div style="font-size: 13px; line-height: 1.6;">
                <div style="margin-bottom: 4px;">
                    <span style="color: #64748b;">机测读数：</span>
                    <span style="font-weight: 600;">${formatAngle(cameraFinalReading)}</span>
                </div>
                <div style="margin-bottom: 4px;">
                    <span style="color: #64748b;">手动读数：</span>
                    <span style="font-weight: 600;">${formatAngle(manualFinalReading)}</span>
                </div>
                <div>
                    <span style="color: #64748b;">误差：</span>
                    <span style="font-weight: 600; color: ${isAccurate ? '#10b981' : '#dc2626'};">${diff.toFixed(2)}′</span>
                </div>
            </div>
            <div style="margin-top: 12px; padding-top: 12px; border-top: 1px dashed #fbbf24; font-size: 12px; color: #92400e;">
                误差在 ±1′ 范围内即为测量准确
            </div>
        </div>
    `;
    
    differenceContent.innerHTML = html;
    resultDiv.style.display = 'block';
}

function parseAngle(angleStr) {
    const parts = angleStr.replace(/[°′]/g, ' ').trim().split(/\s+/);
    let deg = parseFloat(parts[0]) || 0;
    let min = parseFloat(parts[1]) || 0;
    return deg * 60 + min;
}

function formatAngle(totalMinutes) {
    const deg = Math.floor(totalMinutes / 60);
    const min = totalMinutes % 60;
    return `${deg}°${min.toFixed(1)}′`;
}

function saveRecognitionToHistory(result, cameraId, imageData) {
    if (typeof HISTORY_STORAGE !== 'undefined') {
        recognitionHistory = HISTORY_STORAGE.addRecognitionHistory(result, cameraId, imageData) || [];
    } else {
        const historyItem = {
            id: Date.now(),
            cameraId: cameraId,
            timestamp: new Date().toLocaleString('zh-CN'),
            result: result,
            imageData: imageData
        };
        recognitionHistory.unshift(historyItem);
        if (recognitionHistory.length > 30) {
            recognitionHistory.pop();
        }
    }
    updateRecognitionHistoryUI();
}

function updateRecognitionHistoryUI() {
    const historyBtn = document.getElementById('btnRecognitionHistory');
    const historyList = document.getElementById('recognitionHistoryList');
    
    if (recognitionHistory.length === 0) {
        historyBtn.style.display = 'none';
        historyList.innerHTML = '';
        return;
    }
    
    historyBtn.style.display = 'inline-flex';
    
    let html = '';
    recognitionHistory.forEach((item, index) => {
        const result = typeof item.result === 'string' ? JSON.parse(item.result) : item.result;
        const finalReading = result?.results?.find(r => r.label === '最终读数')?.value || '未识别';
        const imageHtml = item.imageData ? `
            <div class="history-image">
                <img src="${item.imageData}" alt="识别照片">
            </div>
        ` : '';
        const itemClass = item.imageData ? 'history-item' : 'history-item no-image';
        html += `
            <div class="${itemClass}" onclick="loadRecognitionHistory(${index})">
                <div class="history-header">
                    <span class="history-camera">${getCameraDisplayName(item.cameraId)}</span>
                    <span class="history-time">${item.timestamp}</span>
                </div>
                <div class="history-content">
                    ${imageHtml}
                    <div class="history-result">
                        <span class="result-label">最终读数</span>
                        <span class="result-value">${finalReading}</span>
                    </div>
                </div>
            </div>
        `;
    });
    
    historyList.innerHTML = html;
}

function loadRecognitionHistory(index) {
    const item = recognitionHistory[index];
    if (!item) return;
    
    displayRecognitionResults(item.result, item.cameraId, item.imageData, true);
    
    closeRecognitionHistory();
}

function openRecognitionHistory() {
    document.getElementById('recognitionHistoryOverlay').classList.add('active');
    document.getElementById('recognitionHistoryDrawer').classList.add('open');
    document.body.style.overflow = 'hidden';
}

function closeRecognitionHistory() {
    document.getElementById('recognitionHistoryOverlay').classList.remove('active');
    document.getElementById('recognitionHistoryDrawer').classList.remove('open');
    document.body.style.overflow = '';
}

function openHistoryModal() {
    const modal = document.getElementById('historyModal');
    modal.classList.add('active');
    updateHistoryModalUI();
}

function closeHistoryModal() {
    const modal = document.getElementById('historyModal');
    modal.classList.remove('active');
}

function getStreamMarkerPrefixLength(buffer) {
    const markers = ['[DONE]', '[ERROR]'];
    let keepLength = 0;
    
    for (const marker of markers) {
        for (let i = 1; i < marker.length; i++) {
            if (buffer.endsWith(marker.slice(0, i))) {
                keepLength = Math.max(keepLength, i);
            }
        }
    }
    
    return keepLength;
}

function consumeStreamBuffer(buffer, onText, onDone, onError) {
    const markers = [
        { type: 'done', value: '[DONE]', index: buffer.indexOf('[DONE]') },
        { type: 'error', value: '[ERROR]', index: buffer.indexOf('[ERROR]') }
    ].filter(marker => marker.index !== -1)
     .sort((a, b) => a.index - b.index);
    
    if (markers.length > 0) {
        const marker = markers[0];
        const textBeforeMarker = buffer.slice(0, marker.index);
        if (textBeforeMarker) {
            onText(textBeforeMarker);
        }
        
        if (marker.type === 'done') {
            onDone();
        } else {
            onError(buffer.slice(marker.index + marker.value.length));
        }
        
        return { finished: true, buffer: '' };
    }
    
    const keepLength = getStreamMarkerPrefixLength(buffer);
    const safeText = buffer.slice(0, buffer.length - keepLength);
    
    if (safeText) {
        onText(safeText);
    }
    
    return { finished: false, buffer: buffer.slice(buffer.length - keepLength) };
}

function getModelHistoryPayload(limit = 6) {
    if (!Array.isArray(chatHistory)) {
        return [];
    }
    
    return chatHistory
        .slice(0, limit)
        .reverse()
        .map(item => ({
            question: String(item.question || '').slice(0, 700),
            answer: String(item.answer || '').slice(0, 1000)
        }))
        .filter(item => item.question || item.answer);
}

function sendQuestion() {
    const input = document.getElementById('questionInput');
    const question = input.value.trim();
    
    if (!question) return;
    
    const sendBtn = document.getElementById('sendBtn');
    sendBtn.disabled = true;
    sendBtn.innerHTML = '<span class="loading"></span>';
    
    addMessage('user', question);
    input.value = '';
    
    const chatMessages = document.getElementById('chatMessages');
    const messageDiv = document.createElement('div');
    messageDiv.className = 'message assistant';
    
    const avatar = document.createElement('div');
    avatar.className = 'avatar';
    avatar.textContent = '🤖';
    
    const contentDiv = document.createElement('div');
    contentDiv.className = 'message-content';
    contentDiv.textContent = '';
    
    messageDiv.appendChild(avatar);
    messageDiv.appendChild(contentDiv);
    chatMessages.appendChild(messageDiv);
    
    fetchWithTimeout('/ask_stream', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json'
        },
        body: JSON.stringify({
            question: question,
            history: getModelHistoryPayload()
        })
    })
    .then(response => {
        if (!response.ok) {
            throw new Error('网络请求失败');
        }
        
        const reader = response.body.getReader();
        const decoder = new TextDecoder('utf-8');
        let fullAnswer = '';
        let streamBuffer = '';
        
        function appendAnswerText(text) {
            fullAnswer += text;
            contentDiv.innerHTML = formatMessageContent(fullAnswer);
            chatMessages.scrollTop = chatMessages.scrollHeight;
        }
        
        function finishAnswer() {
            contentDiv.innerHTML = formatMessageContent(fullAnswer);
            sendBtn.disabled = false;
            sendBtn.innerHTML = '<span>发送</span>';
            addToHistory(question, fullAnswer);
            setTimeout(() => renderMathFormula(contentDiv), 100);
        }
        
        function failAnswer(errorText) {
            contentDiv.textContent = errorText || '问答模型输出失败';
            sendBtn.disabled = false;
            sendBtn.innerHTML = '<span>发送</span>';
            addToHistory(question, contentDiv.textContent);
        }
        
        function read() {
            reader.read().then(({ done, value }) => {
                if (done) {
                    streamBuffer += decoder.decode();
                    if (streamBuffer) {
                        appendAnswerText(streamBuffer);
                        streamBuffer = '';
                    }
                    finishAnswer();
                    return;
                }
                
                streamBuffer += decoder.decode(value, { stream: true });
                const result = consumeStreamBuffer(
                    streamBuffer,
                    appendAnswerText,
                    finishAnswer,
                    failAnswer
                );
                streamBuffer = result.buffer;
                
                if (result.finished) {
                    return;
                }
                
                read();
            }).catch(error => {
                contentDiv.textContent = '网络错误，请稍后重试';
                sendBtn.disabled = false;
                sendBtn.innerHTML = '<span>发送</span>';
                addToHistory(question, contentDiv.textContent);
            });
        }
        
        read();
    })
    .catch(error => {
        if (error.name === 'AbortError') {
            contentDiv.textContent = '请求超时，请稍后重试';
        } else {
            contentDiv.textContent = '网络错误，请稍后重试';
        }
        sendBtn.disabled = false;
        sendBtn.innerHTML = '<span>发送</span>';
        addToHistory(question, contentDiv.textContent);
    });
}

function addMessage(role, content) {
    const chatMessages = document.getElementById('chatMessages');
    const messageDiv = document.createElement('div');
    messageDiv.className = `message ${role}`;
    
    const avatar = document.createElement('div');
    avatar.className = 'avatar';
    avatar.textContent = role === 'user' ? '👤' : '🤖';
    
    const contentDiv = document.createElement('div');
    contentDiv.className = 'message-content';
    contentDiv.innerHTML = formatMessageContent(content);
    
    messageDiv.appendChild(avatar);
    messageDiv.appendChild(contentDiv);
    chatMessages.appendChild(messageDiv);
    chatMessages.scrollTop = chatMessages.scrollHeight;
    
    renderMathFormula(contentDiv);
}

function formatMessageContent(content) {
    if (!content) return '';
    
    let lines = content.split('\n');
    let result = [];
    let inTable = false;
    let tableLines = [];
    
    for (let i = 0; i < lines.length; i++) {
        let line = lines[i];
        let trimmedLine = line.trim();
        
        if (trimmedLine.startsWith('|') && trimmedLine.endsWith('|')) {
            inTable = true;
            tableLines.push(trimmedLine);
        } else if (inTable) {
            if (trimmedLine.startsWith('|') && trimmedLine.endsWith('|')) {
                tableLines.push(trimmedLine);
            } else {
                inTable = false;
                if (tableLines.length > 0) {
                    if (tableLines.length > 1) {
                        result.push(convertTableToHtml(tableLines));
                    } else {
                        result.push(escapeHtml(tableLines[0]));
                    }
                }
                tableLines = [];
                result.push(escapeHtml(line));
            }
        } else {
            result.push(escapeHtml(line));
        }
    }
    
    if (tableLines.length > 0) {
        if (tableLines.length > 1) {
            result.push(convertTableToHtml(tableLines));
        } else {
            result.push(escapeHtml(tableLines[0]));
        }
    }
    
    let formatted = result.join('<br>');
    formatted = formatted.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
    
    return formatted;
}

function escapeHtml(text) {
    if (!text) return '';
    return text
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;');
}

function splitMarkdownTableRow(line) {
    let content = line.trim();
    if (content.startsWith('|')) {
        content = content.slice(1);
    }
    if (content.endsWith('|')) {
        content = content.slice(0, -1);
    }
    
    const cells = [];
    let current = '';
    let inMath = false;
    
    for (let i = 0; i < content.length; i++) {
        const char = content[i];
        const prev = i > 0 ? content[i - 1] : '';
        
        if (char === '$' && prev !== '\\') {
            inMath = !inMath;
            current += char;
            continue;
        }
        
        if (char === '|' && !inMath) {
            cells.push(current.trim());
            current = '';
            continue;
        }
        
        current += char;
    }
    
    cells.push(current.trim());
    return cells;
}

function isMarkdownTableSeparator(cells) {
    return cells.every(cell => /^:?-{3,}:?$/.test(cell.trim()));
}

function convertTableToHtml(lines) {
    let html = '<table style="border-collapse: collapse; margin: 10px 0; width: 100%; font-size: 13px;">';
    
    for (let i = 0; i < lines.length; i++) {
        let cells = splitMarkdownTableRow(lines[i]);
        
        if (i === 1 && isMarkdownTableSeparator(cells)) {
            continue;
        }
        
        html += '<tr>';
        
        for (let cell of cells) {
            let tag = i === 0 ? 'th' : 'td';
            let styles = i === 0 ? 'background: #f0f2f5; font-weight: 600;' : '';
            let escapedCell = cell
                .replace(/&/g, '&amp;')
                .replace(/</g, '&lt;')
                .replace(/>/g, '&gt;');
            html += `<${tag} style="border: 1px solid #ddd; padding: 8px 12px; text-align: left; ${styles}">${escapedCell}</${tag}>`;
        }
        
        html += '</tr>';
    }
    
    html += '</table>';
    return html;
}

function renderMathFormula(element) {
    try {
        if (!window.katex) {
            console.warn('KaTeX not loaded, retrying in 500ms');
            setTimeout(() => renderMathFormula(element), 500);
            return;
        }
        
        const htmlContent = element.innerHTML;
        if (!htmlContent || (!htmlContent.includes('$') && !htmlContent.includes('$$'))) {
            return;
        }
        
        let processedHtml = htmlContent;
        let hasChanges = false;
        
        const displayMathRegex = /\$\$([\s\S]*?)\$\$/g;
        processedHtml = processedHtml.replace(displayMathRegex, (match, content) => {
            hasChanges = true;
            const span = document.createElement('span');
            span.className = 'katex-display';
            try {
                const mathContent = content
                    .replace(/<br\s*\/?>/gi, '\n')
                    .replace(/&amp;/g, '&')
                    .replace(/&lt;/g, '<')
                    .replace(/&gt;/g, '>');
                katex.render(mathContent, span, {
                    displayMode: true,
                    throwOnError: false,
                    strict: 'ignore'
                });
                return span.outerHTML;
            } catch (err) {
                console.error('KaTeX render error:', err);
                return match;
            }
        });
        
        const inlineMathRegex = /\$([^$\n]+?)\$/g;
        processedHtml = processedHtml.replace(inlineMathRegex, (match, content) => {
            if (match.includes('$$')) return match;
            hasChanges = true;
            const span = document.createElement('span');
            span.className = 'katex-inline';
            try {
                const mathContent = content
                    .replace(/&amp;/g, '&')
                    .replace(/&lt;/g, '<')
                    .replace(/&gt;/g, '>');
                katex.render(mathContent, span, {
                    displayMode: false,
                    throwOnError: false,
                    strict: 'ignore'
                });
                return span.outerHTML;
            } catch (err) {
                console.error('KaTeX render error:', err);
                return match;
            }
        });
        
        if (hasChanges) {
            element.innerHTML = processedHtml;
        }
    } catch (err) {
        console.error('Math rendering error:', err);
    }
}

function addToHistory(question, answer) {
    if (typeof HISTORY_STORAGE !== 'undefined') {
        chatHistory = HISTORY_STORAGE.addChatHistory(question, answer) || [];
    } else {
        const history = {
            question: question,
            answer: answer,
            time: new Date().toLocaleString('zh-CN')
        };
        chatHistory.unshift(history);
        if (chatHistory.length > 30) {
            chatHistory.pop();
        }
    }
    updateHistoryModalUI();
}

function updateHistoryModalUI() {
    const historyList = document.getElementById('historyListModal');
    
    if (chatHistory.length === 0) {
        historyList.innerHTML = `
            <div class="empty-state">
                <div class="icon">📋</div>
                <p>暂无历史记录</p>
            </div>
        `;
        return;
    }
    
    historyList.innerHTML = chatHistory.map((item, index) => `
        <div class="history-item-modal" onclick="loadHistory(${index}); closeHistoryModal();">
            <div class="question">${item.question}</div>
            <div class="answer-preview">${item.answer}</div>
            <div class="time">${item.time}</div>
        </div>
    `).join('');
}

function loadHistory(index) {
    const item = chatHistory[index];
    document.getElementById('questionInput').value = item.question;
}

function initResizableCameras() {
    const cameraCards = document.querySelectorAll('.camera-card');
    
    cameraCards.forEach((card, index) => {
        const rightHandle = card.querySelector('.resize-handle-right');
        const bottomHandle = card.querySelector('.resize-handle-bottom');
        const cornerHandle = card.querySelector('.resize-handle-corner');
        
        let startX, startY, startWidth, startHeight;
        let isResizingRight = false;
        let isResizingBottom = false;
        let isResizingCorner = false;
        
        function startResize(e, type) {
            e.preventDefault();
            startX = e.clientX;
            startY = e.clientY;
            startWidth = card.offsetWidth;
            startHeight = card.offsetHeight;
            
            if (type === 'right') isResizingRight = true;
            if (type === 'bottom') isResizingBottom = true;
            if (type === 'corner') {
                isResizingCorner = true;
                isResizingRight = true;
                isResizingBottom = true;
            }
            
            document.addEventListener('mousemove', resize);
            document.addEventListener('mouseup', stopResize);
        }
        
        function resize(e) {
            if (isResizingRight) {
                const width = startWidth + (e.clientX - startX);
                card.style.width = Math.max(200, width) + 'px';
            }
            if (isResizingBottom) {
                const height = startHeight + (e.clientY - startY);
                card.style.height = Math.max(200, height) + 'px';
            }
        }
        
        function stopResize() {
            isResizingRight = false;
            isResizingBottom = false;
            isResizingCorner = false;
            document.removeEventListener('mousemove', resize);
            document.removeEventListener('mouseup', stopResize);
        }
        
        if (rightHandle) {
            rightHandle.addEventListener('mousedown', (e) => startResize(e, 'right'));
        }
        if (bottomHandle) {
            bottomHandle.addEventListener('mousedown', (e) => startResize(e, 'bottom'));
        }
        if (cornerHandle) {
            cornerHandle.addEventListener('mousedown', (e) => startResize(e, 'corner'));
        }
    });
}

function toggleVoiceChat() {
    const modal = document.getElementById('voiceChatModal');
    const btn = document.getElementById('voiceChatBtn');
    
    if (modal.classList.contains('active')) {
        stopVoiceChatSession();
        modal.classList.remove('active');
        btn.classList.remove('active');
    } else {
        modal.classList.add('active');
        btn.classList.add('active');
        startVoiceChatSession();
    }
}

function initVoiceChatRecognition() {
    const SpeechRecognition = getSpeechRecognitionConstructor();
    if (SpeechRecognition) {
        voiceChatRecognition = new SpeechRecognition();
        configureSpeechRecognition(voiceChatRecognition);
        
        voiceChatRecognition.onresult = function(event) {
            let finalTranscript = '';
            let currentInterim = '';
            
            for (let i = event.resultIndex; i < event.results.length; i++) {
                const best = chooseBestSpeechAlternative(event.results[i]);
                const text = normalizeVoiceText(best.transcript || '');

                if (!text) {
                    continue;
                }

                if (event.results[i].isFinal || (best.confidence && best.confidence >= 0.62)) {
                    finalTranscript += text;
                } else {
                    currentInterim += text;
                }
            }
            
            if (currentInterim && currentInterim !== interimTranscript) {
                interimTranscript = currentInterim;
                voiceChatInterimCandidate = currentInterim;
                updateVoiceChatStatus('👂 正在听: ' + currentInterim);

                clearTimeout(voiceChatInterimTimer);
                voiceChatInterimTimer = setTimeout(() => {
                    if (voiceChatInterimCandidate && !isProcessing) {
                        voiceChatFinalSegments.push(voiceChatInterimCandidate);
                        lastTranscript = mergeVoiceSegments(voiceChatFinalSegments);
                        voiceChatInterimCandidate = '';
                        interimTranscript = '';
                        resetSilenceTimer();
                    }
                }, VOICE_INTERIM_COMMIT_MS);
            }
            
            if (finalTranscript.trim()) {
                voiceChatFinalSegments.push(finalTranscript);
                lastTranscript = mergeVoiceSegments(voiceChatFinalSegments);
                voiceChatInterimCandidate = '';
                interimTranscript = '';
                clearTimeout(voiceChatInterimTimer);
                resetSilenceTimer();
            }
        };
        
        voiceChatRecognition.onerror = function(event) {
            console.error('语音识别错误:', event.error);
            if (event.error !== 'no-speech' && event.error !== 'aborted') {
                addVoiceChatMessage('assistant', '语音识别出错: ' + event.error);
                updateVoiceChatStatus('❌ 语音识别出错: ' + event.error);
            }
            if (isVoiceChatActive && !isProcessing) {
                setTimeout(() => restartVoiceChatRecognition(), 500);
            }
        };
        
        voiceChatRecognition.onend = function() {
            if (isVoiceChatActive && !isProcessing) {
                setTimeout(() => restartVoiceChatRecognition(), 300);
            }
        };
    } else {
        updateVoiceChatStatus('❌ 浏览器不支持语音识别');
    }
}

function startVoiceChatSession() {
    if (!voiceChatRecognition) {
        initVoiceChatRecognition();
        if (!voiceChatRecognition) return;
    }
    
    isVoiceChatActive = true;
    isProcessing = false;
    lastTranscript = '';
    interimTranscript = '';
    voiceChatFinalSegments = [];
    voiceChatInterimCandidate = '';
    clearTimeout(voiceChatInterimTimer);
    
    updateVoiceChatStatus('正在校准实验室背景噪声...');
    document.getElementById('volumeIndicator').style.display = 'flex';
    document.getElementById('voiceChatStatusDot').style.backgroundColor = '#10b981';
    startVoiceMonitor(() => {
        updateVoiceChatStatus('环境噪声较高，请靠近麦克风并提高音量');
    });
    
    setTimeout(() => {
        updateVoiceChatStatus('🎙️ 请开始说话...');
        try {
            voiceChatRecognition.start();
        } catch (e) {
            console.error('启动语音识别失败:', e);
            updateVoiceChatStatus('❌ 启动语音识别失败，请检查浏览器麦克风权限');
        }
    }, 350);
}

function stopVoiceChatSession() {
    isVoiceChatActive = false;
    isProcessing = false;
    clearSilenceTimer();
    clearTimeout(voiceChatInterimTimer);
    voiceChatFinalSegments = [];
    voiceChatInterimCandidate = '';
    interimTranscript = '';
    window.speechSynthesis.cancel();
    
    if (voiceChatRecognition) {
        voiceChatRecognition.stop();
    }

    stopVoiceMonitor();
    
    updateVoiceChatStatus('⏹️ 已停止');
    document.getElementById('volumeIndicator').style.display = 'none';
    document.getElementById('voiceChatStatusDot').style.backgroundColor = '#d1d5db';
}

function restartVoiceChatRecognition() {
    if (isVoiceChatActive && !isProcessing) {
        try {
            voiceChatRecognition.start();
        } catch (e) {
            console.error('重启语音识别失败:', e);
            updateVoiceChatStatus('🎙️ 请继续说话...');
        }
    }
}

function resetSilenceTimer() {
    clearSilenceTimer();
    
    if (lastTranscript && lastTranscript.trim()) {
        updateVoiceChatStatus('👂 已识别: ' + lastTranscript);
        
        silenceTimer = setTimeout(() => {
            processVoiceInput();
        }, VOICE_CHAT_SILENCE_MS);
    }
}

function clearSilenceTimer() {
    if (silenceTimer) {
        clearTimeout(silenceTimer);
        silenceTimer = null;
    }
}

async function processVoiceInput() {
    if (!lastTranscript || !lastTranscript.trim() || isProcessing) {
        return;
    }
    
    const message = await normalizeVoiceTextByServer(lastTranscript.trim());
    if (!message) {
        lastTranscript = '';
        voiceChatFinalSegments = [];
        voiceChatInterimCandidate = '';
        resumeVoiceListening();
        return;
    }

    lastTranscript = '';
    interimTranscript = '';
    voiceChatFinalSegments = [];
    voiceChatInterimCandidate = '';
    isProcessing = true;
    
    clearSilenceTimer();
    
    voiceChatRecognition.stop();
    
    updateVoiceChatStatus('⏳ 正在思考...');
    document.getElementById('volumeIndicator').style.display = 'none';
    
    addVoiceChatMessage('user', message);
    
    const messagesContainer = document.getElementById('voiceChatMessages');
    const messageDiv = document.createElement('div');
    messageDiv.className = 'voice-message assistant';
    messageDiv.innerHTML = `
        <div class="voice-avatar">🤖</div>
        <div class="voice-message-content">
            <div class="speaking-indicator">
                <span></span><span></span><span></span>
            </div>
        </div>
    `;
    messagesContainer.appendChild(messageDiv);
    scrollVoiceChatMessages();
    
    fetch('/ask_voice', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json'
        },
        body: JSON.stringify({
            question: message,
            history: getModelHistoryPayload()
        })
    })
    .then(response => {
        if (!response.ok) {
            throw new Error('网络请求失败');
        }
        
        const reader = response.body.getReader();
        const decoder = new TextDecoder('utf-8');
        let fullAnswer = '';
        let streamBuffer = '';
        
        function appendVoiceAnswerText(text) {
            fullAnswer += text;
            messageDiv.querySelector('.voice-message-content').textContent = fullAnswer;
            scrollVoiceChatMessages();
        }
        
        function finishVoiceAnswer() {
            messageDiv.querySelector('.voice-message-content').textContent = fullAnswer;
            
            if (speechOutputEnabled) {
                updateVoiceChatStatus('🔊 正在说话...');
                speakText(fullAnswer, () => {
                    isProcessing = false;
                    resumeVoiceListening();
                });
            } else {
                isProcessing = false;
                resumeVoiceListening();
            }
        }
        
        function failVoiceAnswer(errorText) {
            messageDiv.querySelector('.voice-message-content').textContent = errorText || '问答模型输出失败';
            isProcessing = false;
            resumeVoiceListening();
        }
        
        function read() {
            reader.read().then(({ done, value }) => {
                if (done) {
                    streamBuffer += decoder.decode();
                    if (streamBuffer) {
                        appendVoiceAnswerText(streamBuffer);
                        streamBuffer = '';
                    }
                    finishVoiceAnswer();
                    return;
                }
                
                streamBuffer += decoder.decode(value, { stream: true });
                const result = consumeStreamBuffer(
                    streamBuffer,
                    appendVoiceAnswerText,
                    finishVoiceAnswer,
                    failVoiceAnswer
                );
                streamBuffer = result.buffer;
                
                if (result.finished) {
                    return;
                }
                
                read();
            }).catch(error => {
                messageDiv.querySelector('.voice-message-content').textContent = '网络错误，请稍后重试';
                isProcessing = false;
                resumeVoiceListening();
            });
        }
        
        read();
    })
    .catch(error => {
        messageDiv.querySelector('.voice-message-content').textContent = '网络错误，请稍后重试';
        isProcessing = false;
        resumeVoiceListening();
    });
}

function resumeVoiceListening() {
    if (isVoiceChatActive && !isProcessing) {
        updateVoiceChatStatus('🎙️ 请继续说话...');
        document.getElementById('volumeIndicator').style.display = 'flex';
        document.getElementById('voiceChatStatusDot').style.backgroundColor = '#10b981';
        restartVoiceChatRecognition();
    }
}

function addVoiceChatMessage(role, content) {
    const messagesContainer = document.getElementById('voiceChatMessages');
    const messageDiv = document.createElement('div');
    messageDiv.className = `voice-message ${role}`;
    
    const avatar = document.createElement('div');
    avatar.className = 'voice-avatar';
    avatar.textContent = role === 'user' ? '👤' : '🤖';
    
    const contentDiv = document.createElement('div');
    contentDiv.className = 'voice-message-content';
    contentDiv.textContent = content;
    
    messageDiv.appendChild(avatar);
    messageDiv.appendChild(contentDiv);
    messagesContainer.appendChild(messageDiv);
    
    scrollVoiceChatMessages();
}

function scrollVoiceChatMessages() {
    const messagesContainer = document.getElementById('voiceChatMessages');
    messagesContainer.scrollTop = messagesContainer.scrollHeight;
}

function speakText(text, callback) {
    if (!('speechSynthesis' in window)) {
        console.warn('浏览器不支持语音合成');
        if (callback) callback();
        return;
    }
    
    window.speechSynthesis.cancel();
    
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.lang = 'zh-CN';
    utterance.rate = 0.9;
    utterance.pitch = 1;
    
    utterance.onend = function() {
        console.log('语音播放完成');
        if (callback) callback();
    };
    
    utterance.onerror = function(event) {
        console.error('语音播放错误:', event.error);
        if (callback) callback();
    };
    
    window.speechSynthesis.speak(utterance);
}

function toggleSpeechOutput() {
    const btn = document.getElementById('speechToggleBtn');
    speechOutputEnabled = !speechOutputEnabled;
    
    if (speechOutputEnabled) {
        btn.classList.add('active');
        btn.innerHTML = '🔊 语音输出';
    } else {
        btn.classList.remove('active');
        btn.innerHTML = '🔇 静音输出';
        window.speechSynthesis.cancel();
    }
}

function clearVoiceChat() {
    const messagesContainer = document.getElementById('voiceChatMessages');
    messagesContainer.innerHTML = `
        <div class="voice-message assistant">
            <div class="voice-avatar">🤖</div>
            <div class="voice-message-content">
                你好！我是语音助手。请开始说话，我会自动识别并回答。
            </div>
        </div>
    `;
    voiceChatMessages = [];
    lastTranscript = '';
    interimTranscript = '';
    updateVoiceChatStatus(isVoiceChatActive ? '🎙️ 请继续说话...' : '⏳ 准备中...');
}

function updateVoiceChatStatus(text) {
    const statusText = document.getElementById('voiceChatStatusText');
    if (statusText) {
        statusText.textContent = text;
    }
}

document.addEventListener('DOMContentLoaded', function() {
    initVoiceRecognition();
    initResizableCameras();
    initVoiceChatRecognition();
    initDropZone();
    populateCameraSelects();
    
    document.getElementById('questionInput').addEventListener('keydown', function(e) {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            sendQuestion();
        }
    });
    
    document.getElementById('imageUpload').addEventListener('change', function(e) {
        const files = e.target.files;
        if (!files || files.length === 0) return;
        
        for (let i = 0; i < files.length; i++) {
            const file = files[i];
            const reader = new FileReader();
            
            reader.onload = function(event) {
                const imageData = event.target.result;
                createHistoryImageFromDataUrl(imageData, function(historyImageData) {
                
                const exists = capturedPhotos.some(p => p.data === imageData);
                if (!exists) {
                    const photo = {
                        id: Date.now() + i,
                        data: imageData,
                        cameraId: '导入',
                        timestamp: new Date().toLocaleTimeString('zh-CN')
                    };
                    capturedPhotos.push(photo);
                    
                    if (typeof HISTORY_STORAGE !== 'undefined') {
                        HISTORY_STORAGE.addCapturedPhoto({
                            ...photo,
                            data: historyImageData || imageData
                        });
                    }
                }
                
                updatePhotoDrawer();
                updatePhotoCountBadge();
                
                fetch('/recognize_image', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json'
                    },
                    body: JSON.stringify({
                        image: imageData,
                        type: getRecognitionType('upload'),
                        camera_id: 'upload'
                    })
                })
                .then(response => response.json())
                .then(result => {
                    if (result.success) {
                        displayRecognitionResults(result, '导入', imageData, false, historyImageData);
                    } else {
                        const errorTitle = getErrorTitle(result.message);
                        const errorSuggestion = getErrorSuggestion(result.message);
                        showRecognitionError(errorTitle, result.message, errorSuggestion);
                    }
                })
                .catch(error => {
                    showRecognitionError('网络错误', '无法连接到服务器，请检查网络连接', '请稍后重试，或联系技术支持');
                });
                });
            };
            
            reader.readAsDataURL(file);
        }
        
        e.target.value = '';
    });
});

window.addEventListener('pageshow', function(event) {
    if (!event.persisted) return;

    initHistoryFromStorage();
    updateRecognitionHistoryUI();
    updateHistoryModalUI();
});

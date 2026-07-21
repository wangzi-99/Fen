(function() {
    const CHAT_HISTORY_KEY = 'spectrometer_chat_history';
    const RECOGNITION_HISTORY_KEY = 'spectrometer_recognition_history';
    const CAPTURED_PHOTOS_KEY = 'spectrometer_captured_photos';
    const MAX_HISTORY_SIZE = 30;
    const MAX_STORED_IMAGE_CHARS = 180000;
    const MAX_HISTORY_IMAGE_WIDTH = 720;
    const MAX_HISTORY_IMAGE_HEIGHT = 540;
    const HISTORY_IMAGE_QUALITY = 0.72;

    let chatHistory = [];
    let recognitionHistory = [];
    let capturedPhotos = [];

    function loadFromStorage(key, defaultValue) {
        try {
            const data = localStorage.getItem(key);
            return data ? JSON.parse(data) : defaultValue;
        } catch (e) {
            console.error('加载存储数据失败:', e);
            return defaultValue;
        }
    }

    function ensureArray(value) {
        return Array.isArray(value) ? value : [];
    }

    function refreshFromStorage() {
        chatHistory = ensureArray(loadFromStorage(CHAT_HISTORY_KEY, []));
        recognitionHistory = ensureArray(loadFromStorage(RECOGNITION_HISTORY_KEY, []));
        capturedPhotos = ensureArray(loadFromStorage(CAPTURED_PHOTOS_KEY, []));
    }

    function isImageDataUrl(imageData) {
        return typeof imageData === 'string' && imageData.startsWith('data:image/');
    }

    function resizeImageDataUrl(imageData, maxWidth, maxHeight, quality) {
        if (!isImageDataUrl(imageData) || typeof document === 'undefined') {
            return imageData;
        }

        try {
            const image = new Image();
            image.src = imageData;

            if (!image.complete || !image.naturalWidth || !image.naturalHeight) {
                return imageData;
            }

            const scale = Math.min(1, maxWidth / image.naturalWidth, maxHeight / image.naturalHeight);
            const width = Math.max(1, Math.round(image.naturalWidth * scale));
            const height = Math.max(1, Math.round(image.naturalHeight * scale));
            const canvas = document.createElement('canvas');
            canvas.width = width;
            canvas.height = height;
            const ctx = canvas.getContext('2d');
            ctx.drawImage(image, 0, 0, width, height);
            return canvas.toDataURL('image/jpeg', quality);
        } catch (e) {
            console.warn('压缩历史图片失败:', e);
            return imageData;
        }
    }

    function compactImageData(imageData) {
        if (typeof imageData !== 'string') {
            return '';
        }

        if (imageData.length <= MAX_STORED_IMAGE_CHARS) {
            return imageData;
        }

        const resized = resizeImageDataUrl(
            imageData,
            MAX_HISTORY_IMAGE_WIDTH,
            MAX_HISTORY_IMAGE_HEIGHT,
            HISTORY_IMAGE_QUALITY
        );
        if (typeof resized === 'string' && resized.length <= MAX_STORED_IMAGE_CHARS) {
            return resized;
        }

        const smaller = resizeImageDataUrl(imageData, 420, 320, 0.58);
        return typeof smaller === 'string' && smaller.length <= MAX_STORED_IMAGE_CHARS ? smaller : '';
    }

    function normalizeRecognitionItem(item) {
        return {
            id: item?.id || Date.now(),
            cameraId: item?.cameraId || item?.camera_id || '',
            timestamp: item?.timestamp || item?.time || new Date().toLocaleString('zh-CN'),
            result: item?.result || null,
            imageData: compactImageData(item?.imageData)
        };
    }

    function normalizeCapturedPhoto(photo) {
        return {
            id: photo?.id || Date.now(),
            data: compactImageData(photo?.data),
            cameraId: photo?.cameraId || photo?.camera_id || '',
            timestamp: photo?.timestamp || new Date().toLocaleTimeString('zh-CN')
        };
    }

    function prepareForStorage(key, value) {
        const list = ensureArray(value);

        if (key === RECOGNITION_HISTORY_KEY) {
            return list.map(normalizeRecognitionItem);
        }

        if (key === CAPTURED_PHOTOS_KEY) {
            return list.map(normalizeCapturedPhoto);
        }

        return list;
    }

    function saveToStorage(key, value) {
        let preparedValue = prepareForStorage(key, value);
        try {
            localStorage.setItem(key, JSON.stringify(preparedValue));
            return preparedValue;
        } catch (e) {
            console.error('保存存储数据失败:', e);
            try {
                preparedValue = prepareForStorage(key, preparedValue).slice(0, Math.max(6, Math.floor(preparedValue.length / 2)));
                if (key !== RECOGNITION_HISTORY_KEY) {
                    localStorage.setItem(
                        RECOGNITION_HISTORY_KEY,
                        JSON.stringify(prepareForStorage(RECOGNITION_HISTORY_KEY, recognitionHistory).slice(0, 12))
                    );
                }
                if (key !== CAPTURED_PHOTOS_KEY) {
                    localStorage.setItem(
                        CAPTURED_PHOTOS_KEY,
                        JSON.stringify(capturedPhotos.map(normalizeCapturedPhoto).slice(0, 12))
                    );
                }
                localStorage.setItem(key, JSON.stringify(preparedValue));
                return preparedValue;
            } catch (retryError) {
                console.error('压缩历史图片后仍无法保存:', retryError);
            }
            return preparedValue;
        }
    }

    function initStorage() {
        refreshFromStorage();
    }

    function getFinalReading(result) {
        let parsedResult = result;

        if (typeof parsedResult === 'string') {
            try {
                parsedResult = JSON.parse(parsedResult);
            } catch (e) {
                return '';
            }
        }

        return parsedResult?.results?.find(item => item.label === '最终读数')?.value || '';
    }

    function isSameRecognitionItem(a, b) {
        return String(a.cameraId) === String(b.cameraId) &&
            getFinalReading(a.result) === getFinalReading(b.result) &&
            JSON.stringify(a.result) === JSON.stringify(b.result);
    }

    initStorage();

    window.HISTORY_STORAGE = {
        getChatHistory: function() {
            refreshFromStorage();
            return chatHistory;
        },

        getRecognitionHistory: function() {
            refreshFromStorage();
            return recognitionHistory;
        },

        getCapturedPhotos: function() {
            refreshFromStorage();
            return capturedPhotos;
        },

        addChatHistory: function(question, answer) {
            refreshFromStorage();
            const history = {
                question: question,
                answer: answer,
                time: new Date().toLocaleString('zh-CN')
            };
            
            const exists = chatHistory.some(item => item.question === question && item.answer === answer);
            if (exists) {
                return chatHistory;
            }
            
            chatHistory.unshift(history);
            
            if (chatHistory.length > MAX_HISTORY_SIZE) {
                chatHistory.pop();
            }
            
            chatHistory = saveToStorage(CHAT_HISTORY_KEY, chatHistory);
            return chatHistory;
        },

        addRecognitionHistory: function(result, cameraId, imageData) {
            refreshFromStorage();
            const historyItem = normalizeRecognitionItem({
                id: Date.now(),
                cameraId: cameraId,
                timestamp: new Date().toLocaleString('zh-CN'),
                result: result,
                imageData: imageData
            });
            
            const exists = recognitionHistory.some(item => isSameRecognitionItem(item, historyItem));
            if (exists) {
                return recognitionHistory;
            }
            
            recognitionHistory.unshift(historyItem);
            
            if (recognitionHistory.length > MAX_HISTORY_SIZE) {
                recognitionHistory.pop();
            }
            
            recognitionHistory = saveToStorage(RECOGNITION_HISTORY_KEY, recognitionHistory);
            return recognitionHistory;
        },

        addCapturedPhoto: function(photo) {
            refreshFromStorage();
            const normalizedPhoto = normalizeCapturedPhoto(photo);
            const exists = capturedPhotos.some(item =>
                item.data === normalizedPhoto.data ||
                (String(item.cameraId) === String(normalizedPhoto.cameraId) &&
                    item.timestamp === normalizedPhoto.timestamp)
            );
            if (exists) {
                return capturedPhotos;
            }
            
            capturedPhotos.unshift(normalizedPhoto);
            
            if (capturedPhotos.length > 20) {
                capturedPhotos.pop();
            }
            
            capturedPhotos = saveToStorage(CAPTURED_PHOTOS_KEY, capturedPhotos);
            return capturedPhotos;
        },

        removeCapturedPhoto: function(photoId) {
            refreshFromStorage();
            capturedPhotos = capturedPhotos.filter(photo => photo.id !== photoId);
            capturedPhotos = saveToStorage(CAPTURED_PHOTOS_KEY, capturedPhotos);
            return capturedPhotos;
        },

        clearChatHistory: function() {
            chatHistory = [];
            chatHistory = saveToStorage(CHAT_HISTORY_KEY, chatHistory);
        },

        clearRecognitionHistory: function() {
            recognitionHistory = [];
            recognitionHistory = saveToStorage(RECOGNITION_HISTORY_KEY, recognitionHistory);
        },

        clearCapturedPhotos: function() {
            capturedPhotos = [];
            capturedPhotos = saveToStorage(CAPTURED_PHOTOS_KEY, capturedPhotos);
        },

        clearAll: function() {
            chatHistory = [];
            recognitionHistory = [];
            capturedPhotos = [];
            chatHistory = saveToStorage(CHAT_HISTORY_KEY, chatHistory);
            recognitionHistory = saveToStorage(RECOGNITION_HISTORY_KEY, recognitionHistory);
            capturedPhotos = saveToStorage(CAPTURED_PHOTOS_KEY, capturedPhotos);
        }
    };

    window.addEventListener('storage', function(event) {
        if ([CHAT_HISTORY_KEY, RECOGNITION_HISTORY_KEY, CAPTURED_PHOTOS_KEY].includes(event.key)) {
            refreshFromStorage();
        }
    });
})();

// DMV Biometric Security Suite Demo — Client JavaScript (Vietnamese, Direct Local Files & Number Input Version)

// Global application state
const state = {
    modelStatus: 'Chưa tải',
    galleryCount: 0,
    selectedInputs: {
        probe: null,   // { type: 'file', file: File, filename: str }
        ref: null,
        ident: null,
        spoof: null,
        enroll: null
    },
    lastLiveness: {
        probe: null,
        ref: null,
        ident: null
    }
};

// Initialize App on DOMContentLoaded
document.addEventListener('DOMContentLoaded', () => {
    initTabs();
    initThresholdInputs();
    initDropzones();
    initBatchUploads();
    startStatusPolling();
});

// ---------------------------------------------------------------------------
// 1. Navigation Tabs
// ---------------------------------------------------------------------------
function initTabs() {
    const tabBtns = document.querySelectorAll('.tab-btn');
    const tabPanes = document.querySelectorAll('.tab-pane');

    tabBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            const targetId = btn.getAttribute('data-tab');

            tabBtns.forEach(b => b.classList.remove('active'));
            tabPanes.forEach(p => p.classList.remove('active'));

            btn.classList.add('active');
            document.getElementById(targetId).classList.add('active');
        });
    });
}

// ---------------------------------------------------------------------------
// 2. Threshold Number Inputs
// ---------------------------------------------------------------------------
function initThresholdInputs() {
    const authThresh = document.getElementById('auth-threshold');
    if (authThresh) {
        authThresh.addEventListener('input', () => {
            let val = parseFloat(authThresh.value);
            if (!isNaN(val)) {
                const marker = document.getElementById('auth-threshold-marker');
                if (marker) marker.style.left = `${Math.max(0, Math.min(100, ((val + 1.0) / 2.0) * 100))}%`;
            }
        });
    }
    const spoofThresh = document.getElementById('spoof-threshold');
    if (spoofThresh) {
        spoofThresh.addEventListener('input', () => {
            if (state.lastLiveness && state.lastLiveness.probe) updateLivenessBadge('probe', state.lastLiveness.probe);
            if (state.lastLiveness && state.lastLiveness.ref) updateLivenessBadge('ref', state.lastLiveness.ref);
            if (state.lastLiveness && state.lastLiveness.ident) updateLivenessBadge('ident', state.lastLiveness.ident);
        });
    }
}

// ---------------------------------------------------------------------------
// 3. Dropzones & File Uploads
// ---------------------------------------------------------------------------
function initDropzones() {
    const targets = ['probe', 'ref', 'ident', 'spoof', 'enroll'];

    targets.forEach(t => {
        const dropzone = document.getElementById(`dropzone-${t}`);
        const fileInput = document.getElementById(`file-${t}`);
        if (!dropzone || !fileInput) return;

        dropzone.addEventListener('click', () => fileInput.click());

        dropzone.addEventListener('dragover', (e) => {
            e.preventDefault();
            dropzone.classList.add('dragover');
        });

        dropzone.addEventListener('dragleave', () => {
            dropzone.classList.remove('dragover');
        });

        dropzone.addEventListener('drop', (e) => {
            e.preventDefault();
            dropzone.classList.remove('dragover');
            if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
                handleFileSelect(t, e.dataTransfer.files[0]);
            }
        });

        fileInput.addEventListener('change', (e) => {
            if (e.target.files && e.target.files.length > 0) {
                handleFileSelect(t, e.target.files[0]);
            }
        });
    });
}

function handleFileSelect(target, file) {
    if (!file.type.startsWith('image/')) {
        alert('Vui lòng chọn tệp hình ảnh hợp lệ (PNG, JPG, BMP...)!');
        return;
    }

    state.selectedInputs[target] = { type: 'file', file: file, filename: file.name };

    const reader = new FileReader();
    reader.onload = (e) => {
        renderPreview(target, e.target.result, file.name, 'Tệp chọn từ máy tính');
    };
    reader.readAsDataURL(file);
}

function renderPreview(target, imgSrc, title, subtitle) {
    const previewArea = document.getElementById(`preview-${target}`);
    const infoEl = document.getElementById(`info-${target}`);
    const badge = document.getElementById(`badge-${target}-liveness`);

    if (previewArea) {
        previewArea.innerHTML = `
            <img src="${imgSrc}" alt="${title}">
            <p>${title}</p>
            <span>${subtitle}</span>
        `;
    }
    if (infoEl) {
        infoEl.textContent = `Đã chọn: ${title}`;
    }
    if (badge) {
        badge.className = 'badge badge-neutral';
        badge.textContent = 'Thật/giả mạo: ---';
        if (state.lastLiveness) state.lastLiveness[target] = null;
    }
}

// ---------------------------------------------------------------------------
// 4. Server Polling & Status
// ---------------------------------------------------------------------------
async function startStatusPolling() {
    await checkStatus();
    setInterval(checkStatus, 3000);
}

async function checkStatus() {
    try {
        const res = await fetch('/api/status');
        if (!res.ok) return;
        const data = await res.json();

        const modelInfo = data.model;
        const modelPill = document.getElementById('status-model');
        const devicePill = document.getElementById('status-device');
        const galleryPill = document.getElementById('status-gallery');

        if (modelInfo.status === 'Ready') {
            modelPill.classList.add('ready');
            modelPill.innerHTML = `<span class="status-dot"></span><span class="status-text">Mô hình: DMV</span>`;
            devicePill.innerHTML = `<span class="status-icon">⚡</span><span class="status-text">Thiết bị: ${modelInfo.device.toUpperCase()}</span>`;
        } else {
            modelPill.classList.remove('ready');
            modelPill.innerHTML = `<span class="status-dot pulsing"></span><span class="status-text">Mô hình: Đang khởi tạo...</span>`;
        }

        state.galleryCount = data.gallery_enrolled;
        if (galleryPill) {
            galleryPill.innerHTML = `<span class="status-icon">👥</span><span class="status-text">Kho mẫu: ${data.gallery_enrolled} ID</span>`;
        }
        const identCountEl = document.getElementById('ident-gallery-count');
        if (identCountEl) {
            identCountEl.textContent = `${data.gallery_enrolled} ID đã thêm`;
        }
    } catch (e) {
        const modelPill = document.getElementById('status-model');
        if (modelPill) {
            modelPill.classList.remove('ready');
            modelPill.innerHTML = `<span class="status-dot pulsing"></span><span class="status-text">Mô hình: Đang kết nối lại...</span>`;
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Gallery Batch Upload from Local Computer
// ---------------------------------------------------------------------------
function initBatchUploads() {
    const folderInput = document.getElementById('folder-upload-input');
    const filesInput = document.getElementById('files-upload-input');

    const handleBatch = async (files) => {
        if (!files || files.length === 0) return;
        
        try {
            alert(`⏳ Đang xử lý ${files.length} tệp ảnh được chọn từ máy tính của bạn... Vui lòng nhấn OK và đợi trong giây lát!`);
            const formData = new FormData();
            for (let i = 0; i < files.length; i++) {
                formData.append('files', files[i]);
            }
            formData.append('max_images', '100');

            const res = await fetch('/api/gallery/enroll-batch-upload', { method: 'POST', body: formData });
            if (!res.ok) throw new Error('Lỗi tải lên và xử lý ảnh hàng loạt');
            const data = await res.json();

            alert(`✅ Đã thêm thành công ${data.enrolled_in_batch} ID từ máy tính vào kho dữ liệu! Tổng số ID hiện có trong hệ thống: ${data.total_gallery}`);
            checkStatus();
        } catch (e) {
            alert(`❌ Lỗi khi tải ảnh vào kho: ${e.message}`);
        } finally {
            if (folderInput) folderInput.value = '';
            if (filesInput) filesInput.value = '';
        }
    };

    if (folderInput) {
        folderInput.addEventListener('change', (e) => handleBatch(e.target.files));
    }
    if (filesInput) {
        filesInput.addEventListener('change', (e) => handleBatch(e.target.files));
    }
}

// ---------------------------------------------------------------------------
// 6. Task 1: Authentication (Xác thực 1-to-1)
// ---------------------------------------------------------------------------
document.getElementById('btn-verify-match')?.addEventListener('click', async () => {
    const probe = state.selectedInputs.probe;
    const ref = state.selectedInputs.ref;

    if (!probe || !ref) {
        alert('Vui lòng chọn đầy đủ cả Mẫu kiểm tra và Mẫu gốc từ máy tính của bạn!');
        return;
    }

    let thresh = parseFloat(document.getElementById('auth-threshold').value);
    if (isNaN(thresh) || thresh < 0 || thresh > 1) {
        alert('Vui lòng nhập ngưỡng xác thực hợp lệ từ 0.00 đến 1.00!');
        return;
    }

    const btn = document.getElementById('btn-verify-match');
    const origText = btn.innerHTML;
    btn.innerHTML = `<span>⚡ Đang so sánh đặc trưng...</span>`;
    btn.disabled = true;

    try {
        const spoofThreshEl = document.getElementById('spoof-threshold');
        const spoofThresh = (spoofThreshEl && !isNaN(parseFloat(spoofThreshEl.value))) ? parseFloat(spoofThreshEl.value) : 0.6172;
        const formData = new FormData();
        formData.append('probe_file', probe.file);
        formData.append('ref_file', ref.file);
        formData.append('threshold', thresh);
        formData.append('spoof_threshold', spoofThresh);

        const res = await fetch('/api/authenticate', {
            method: 'POST',
            body: formData
        });

        if (!res.ok) {
            const err = await res.json();
            throw new Error(err.detail || 'Lỗi xác thực');
        }

        const data = await res.json();
        displayAuthResults(data);
    } catch (e) {
        alert(`Lỗi trong quá trình xác thực: ${e.message}`);
    } finally {
        btn.innerHTML = origText;
        btn.disabled = false;
    }
});

function displayAuthResults(data) {
    const panel = document.getElementById('auth-results-panel');
    const banner = document.getElementById('auth-banner');
    const icon = document.getElementById('auth-banner-icon');
    const verdictText = document.getElementById('auth-verdict-text');
    const verdictSub = document.getElementById('auth-verdict-sub');
    const simVal = document.getElementById('auth-similarity-val');
    const simBar = document.getElementById('auth-similarity-bar');
    const timeVal = document.getElementById('auth-time-val');
    const matchInd = document.getElementById('auth-match-indicator');

    panel.classList.remove('hidden');

    const simDec = data.similarity.toFixed(4);
    const simBarW = Math.max(0, Math.min(100, ((data.similarity + 1.0) / 2.0) * 100));
    simVal.textContent = simDec;
    simBar.style.width = `${simBarW}%`;
    timeVal.textContent = `${data.inference_ms} ms`;

    // Liveness badges
    updateLivenessBadge('probe', data.probe_liveness);
    updateLivenessBadge('ref', data.ref_liveness);

    if (data.verified) {
        banner.classList.remove('rejected');
        icon.textContent = '✓';
        verdictText.textContent = 'KHỚP VÂN TAY (CHẤP NHẬN)';
        verdictSub.textContent = `Độ tin cậy cao (Tương đồng ${simDec} ≥ Ngưỡng ${Number(data.threshold).toFixed(4)}).`;
        matchInd.className = 'connector-circle verified';
        matchInd.innerHTML = `<span>KHỚP</span>`;
    } else {
        banner.classList.add('rejected');
        icon.textContent = '✕';
        verdictText.textContent = 'KHÔNG KHỚP (TỪ CHỐI)';
        verdictSub.textContent = `Độ tương đồng thấp (Tương đồng ${simDec} < Ngưỡng ${Number(data.threshold).toFixed(4)}).`;
        matchInd.className = 'connector-circle rejected';
        matchInd.innerHTML = `<span>KHÁC</span>`;
    }

    panel.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

function updateLivenessBadge(target, liveData) {
    const badge = document.getElementById(`badge-${target}-liveness`);
    if (!badge || !liveData) return;

    if (state.lastLiveness) state.lastLiveness[target] = liveData;

    const spoofThreshEl = document.getElementById('spoof-threshold');
    const spoofThresh = (spoofThreshEl && !isNaN(parseFloat(spoofThreshEl.value))) ? parseFloat(spoofThreshEl.value) : 0.6172;
    const isSpoof = liveData.spoof_prob >= spoofThresh;

    if (!isSpoof) {
        badge.className = 'badge badge-live';
        badge.textContent = `🟢 Vân tay thật (${liveData.live_prob.toFixed(4)})`;
    } else {
        badge.className = 'badge badge-spoof';
        badge.textContent = `🔴 Nguy cơ giả mạo (${liveData.spoof_prob.toFixed(4)})`;
    }
}

// ---------------------------------------------------------------------------
// 7. Task 2: Identification (Nhận dạng 1-to-N)
// ---------------------------------------------------------------------------
document.getElementById('btn-clear-gallery')?.addEventListener('click', async () => {
    if (!confirm('Bạn có chắc chắn muốn xóa toàn bộ danh sách vân tay trong kho mẫu?')) return;

    try {
        await fetch('/api/gallery/clear', { method: 'POST' });
        checkStatus();
        document.getElementById('ident-results-list').innerHTML = `
            <div class="empty-state">
                <div class="empty-icon">🗑️</div>
                <p>Danh sách đã xóa. Vui lòng thêm thư mục hoặc ảnh từ máy tính để tìm kiếm.</p>
            </div>
        `;
    } catch (e) {
        alert('Lỗi khi xóa danh sách');
    }
});

function openAddIdModal() {
    document.getElementById('modal-add-id').classList.remove('hidden');
}

function closeAddIdModal() {
    document.getElementById('modal-add-id').classList.add('hidden');
}

async function openGalleryListModal() {
    const modal = document.getElementById('modal-gallery-list');
    const container = document.getElementById('gallery-list-content');
    const totalSpan = document.getElementById('gallery-list-total');
    
    modal.classList.remove('hidden');
    container.innerHTML = `<div class="empty-gallery-hint">⏳ Đang tải danh sách...</div>`;
    
    try {
        const res = await fetch('/api/gallery');
        const data = await res.json();
        totalSpan.textContent = data.total || 0;
        
        if (!data.gallery || data.gallery.length === 0) {
            container.innerHTML = `<div class="empty-gallery-hint">Kho mẫu hiện chưa có vân tay nào. Vui lòng thêm ảnh từ máy!</div>`;
            return;
        }
        
        container.innerHTML = data.gallery.map((item) => {
            const displayName = item.name || item.id;
            return `
                <div class="gallery-item-row">
                    <div class="gallery-item-name" title="${displayName}">${displayName}</div>
                    <button class="gallery-item-delete" onclick="deleteGalleryItem('${item.id}')">
                        <span>🗑️ Xóa</span>
                    </button>
                </div>
            `;
        }).join('');
    } catch (e) {
        container.innerHTML = `<div class="empty-gallery-hint">❌ Lỗi tải danh sách: ${e.message}</div>`;
    }
}

function closeGalleryListModal() {
    document.getElementById('modal-gallery-list').classList.add('hidden');
}

async function deleteGalleryItem(idStr) {
    if (!confirm(`Bạn có chắc muốn xóa vân tay "${idStr}" khỏi danh sách không?`)) return;
    try {
        const res = await fetch(`/api/gallery/${encodeURIComponent(idStr)}`, { method: 'DELETE' });
        if (!res.ok) throw new Error('Lỗi khi xóa mẫu vân tay');
        await openGalleryListModal();
        checkStatus();
    } catch (e) {
        alert(`❌ Lỗi khi xóa: ${e.message}`);
    }
}

document.getElementById('btn-clear-from-modal')?.addEventListener('click', async () => {
    if (!confirm('Bạn có chắc chắn muốn xóa toàn bộ danh sách vân tay mẫu trong Gallery không?')) return;
    try {
        const res = await fetch('/api/gallery/clear', { method: 'POST' });
        await res.json();
        closeGalleryListModal();
        checkStatus();
        alert('🗑️ Đã xóa toàn bộ danh sách thành công!');
    } catch (e) {
        alert('Lỗi khi xóa danh sách');
    }
});

document.getElementById('btn-submit-enroll')?.addEventListener('click', async () => {
    const enrollInput = state.selectedInputs.enroll;

    if (!enrollInput || !enrollInput.file) {
        alert('Vui lòng chọn ảnh vân tay từ máy tính của bạn!');
        return;
    }

    const autoName = enrollInput.file.name.replace(/\.[^/.]+$/, "");
    const btn = document.getElementById('btn-submit-enroll');
    const origText = btn.innerHTML;
    btn.innerHTML = `<span>⏳ Đang xử lý...</span>`;
    btn.disabled = true;

    try {
        const formData = new FormData();
        formData.append('identity_name', autoName);
        formData.append('image_file', enrollInput.file);

        const res = await fetch('/api/gallery/enroll-image', { method: 'POST', body: formData });
        if (!res.ok) throw new Error('Lỗi thêm ảnh');
        const data = await res.json();

        alert(`✅ Đã thêm thành công ID "${data.enrolled_id}" vào danh sách! Tổng số ID: ${data.total_gallery}`);
        closeAddIdModal();
        checkStatus();
        state.selectedInputs.enroll = null;
    } catch (e) {
        alert(`❌ Lỗi khi thêm ID: ${e.message}`);
    } finally {
        btn.innerHTML = origText;
        btn.disabled = false;
    }
});

document.getElementById('btn-search-gallery')?.addEventListener('click', async () => {
    const identInput = state.selectedInputs.ident;
    if (!identInput || !identInput.file) {
        alert('Vui lòng chọn ảnh vân tay từ máy tính cần tìm kiếm!');
        return;
    }

    if (state.galleryCount === 0) {
        alert('Kho vân tay hiện đang trống. Vui lòng thêm thư mục hoặc ảnh từ máy của bạn vào danh sách trước khi tìm kiếm!');
        return;
    }

    let topk = parseInt(document.getElementById('ident-topk').value, 10);
    if (isNaN(topk) || topk < 1 || topk > 50) {
        alert('Vui lòng nhập số kết quả Top-K hợp lệ từ 1 đến 50!');
        return;
    }

    const btn = document.getElementById('btn-search-gallery');
    const origText = btn.innerHTML;
    btn.innerHTML = `<span>🔍 Đang tìm trong ${state.galleryCount} ID...</span>`;
    btn.disabled = true;

    try {
        const spoofThreshEl = document.getElementById('spoof-threshold');
        const spoofThresh = (spoofThreshEl && !isNaN(parseFloat(spoofThreshEl.value))) ? parseFloat(spoofThreshEl.value) : 0.6172;
        const formData = new FormData();
        formData.append('probe_file', identInput.file);
        formData.append('top_k', topk);
        formData.append('spoof_threshold', spoofThresh);

        const res = await fetch('/api/identify', { method: 'POST', body: formData });
        if (!res.ok) {
            const err = await res.json();
            throw new Error(err.detail || 'Lỗi tìm kiếm');
        }

        const data = await res.json();
        if (data.probe_liveness) {
            updateLivenessBadge('ident', data.probe_liveness);
        }
        displayIdentResults(data);
    } catch (e) {
        alert(`Lỗi trong quá trình tìm kiếm: ${e.message}`);
    } finally {
        btn.innerHTML = origText;
        btn.disabled = false;
    }
});

function displayIdentResults(data) {
    const container = document.getElementById('ident-results-list');
    const timeVal = document.getElementById('ident-time-val');
    timeVal.textContent = `⏱️ ${data.inference_ms} ms (${data.total_enrolled} ID)`;

    if (!data.top_matches || data.top_matches.length === 0) {
        container.innerHTML = `<div class="empty-state"><p>Không tìm thấy mẫu phù hợp trong danh sách.</p></div>`;
        return;
    }

    container.innerHTML = data.top_matches.map((item, idx) => {
        const rank = idx + 1;
        const simDec = item.similarity.toFixed(4);
        const simBarW = Math.max(0, Math.min(100, ((item.similarity + 1.0) / 2.0) * 100));
        const isUpload = !item.image_path || item.image_path.startsWith('upload_') || item.image_path === 'uploaded_image';
        const thumbHtml = isUpload
            ? `<div class="leaderboard-icon-box">👤</div>`
            : `<img class="leaderboard-thumb" src="/api/sample-image?path=${encodeURIComponent(item.image_path)}" alt="Hạng ${rank}" onerror="this.outerHTML='<div class=\\'leaderboard-icon-box\\'>👤</div>'">`;

        return `
            <div class="leaderboard-card ${rank === 1 ? 'rank-1' : ''}">
                <div class="rank-badge">#${rank}</div>
                ${thumbHtml}
                <div class="leaderboard-info">
                    <h4>${item.name}</h4>
                    <div class="sim-bar-bg">
                        <div class="sim-bar-fill" style="width: ${simBarW}%"></div>
                    </div>
                </div>
                <div class="leaderboard-score">${simDec}</div>
            </div>
        `;
    }).join('');
}

// ---------------------------------------------------------------------------
// 8. Task 3: Spoof Detection (Phát hiện giả mạo)
// ---------------------------------------------------------------------------
document.getElementById('btn-detect-spoof')?.addEventListener('click', async () => {
    const spoofInput = state.selectedInputs.spoof;
    if (!spoofInput || !spoofInput.file) {
        alert('Vui lòng chọn mẫu vân tay từ máy tính cần phân tích thật/giả mạo!');
        return;
    }

    let thresh = parseFloat(document.getElementById('spoof-threshold').value);
    if (isNaN(thresh) || thresh <= 0 || thresh >= 1) {
        alert('Vui lòng nhập ngưỡng giả mạo hợp lệ từ 0.01 đến 0.99!');
        return;
    }

    const btn = document.getElementById('btn-detect-spoof');
    const origText = btn.innerHTML;
    btn.innerHTML = `<span>🛡️ Đang phân tích thật/giả mạo...</span>`;
    btn.disabled = true;

    try {
        const formData = new FormData();
        formData.append('image_file', spoofInput.file);
        formData.append('threshold', thresh);

        const res = await fetch('/api/detect_spoof', { method: 'POST', body: formData });
        if (!res.ok) {
            const err = await res.json();
            throw new Error(err.detail || 'Lỗi phân tích giả mạo');
        }

        const data = await res.json();
        displaySpoofResults(data);
    } catch (e) {
        alert(`Lỗi trong quá trình phân tích: ${e.message}`);
    } finally {
        btn.innerHTML = origText;
        btn.disabled = false;
    }
});

function displaySpoofResults(data) {
    const box = document.getElementById('spoof-verdict-box');
    const icon = document.getElementById('spoof-verdict-icon');
    const text = document.getElementById('spoof-verdict-text');
    const desc = document.getElementById('spoof-verdict-desc');
    const timeVal = document.getElementById('spoof-time-val');

    timeVal.textContent = `⏱️ ${data.inference_ms} ms`;

    const liveDec = data.live_probability.toFixed(4);
    const spoofDec = data.spoof_probability.toFixed(4);
    const liveBarW = Math.max(0, Math.min(100, data.live_probability * 100));
    const spoofBarW = Math.max(0, Math.min(100, data.spoof_probability * 100));

    document.getElementById('val-live-prob').textContent = liveDec;
    document.getElementById('bar-live-prob').style.width = `${liveBarW}%`;

    document.getElementById('val-spoof-prob').textContent = spoofDec;
    document.getElementById('bar-spoof-prob').style.width = `${spoofBarW}%`;

    box.className = 'verdict-box';
    if (!data.is_spoof) {
        box.classList.add('live');
        icon.textContent = '🟢';
        text.textContent = 'VÂN TAY THẬT';
        desc.textContent = `Mẫu vân tay có xác suất rất cao là của người sống (${liveDec} Thật).`;
    } else {
        box.classList.add('spoof');
        icon.textContent = '🔴';
        text.textContent = 'GIẢ MẠO (PHÁT HIỆN TẤN CÔNG)';
        desc.textContent = `Phát hiện rủi ro giả mạo cao / vật liệu nhân tạo (${spoofDec} Giả mạo ≥ Ngưỡng ${Number(data.threshold).toFixed(4)}).`;
    }
}

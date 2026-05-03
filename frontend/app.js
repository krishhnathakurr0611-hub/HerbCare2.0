// ============================================================
// app.js — Plant Advisory System Dashboard
// Handles: Image upload, API calls, Chart.js, Dynamic DOM
// ============================================================

const API = '';  // Same origin — FastAPI serves both frontend and API

// ============================================================
// State
// ============================================================
let forecastChart = null;
let currentForecastData = null;
let selectedFile = null;
let lastClassificationResult = null; // Store last CNN result for advisory re-runs

// ============================================================
// Utilities
// ============================================================

function showLoading(msg = 'Analyzing...') {
    document.getElementById('loading-overlay').classList.remove('hidden');
    document.getElementById('loading-msg').textContent = msg;
}

function hideLoading() {
    document.getElementById('loading-overlay').classList.add('hidden');
}

function toast(msg, type = 'success') {
    const container = document.getElementById('toast-container');
    const el = document.createElement('div');
    el.className = `toast ${type}`;
    el.textContent = msg;
    container.appendChild(el);
    setTimeout(() => el.remove(), 4000);
}

function show(id) { document.getElementById(id)?.classList.remove('hidden'); }
function hide(id) { document.getElementById(id)?.classList.add('hidden'); }

function getWeatherIcon(description) {
    if (!description) return '🌤';
    const d = description.toLowerCase();
    if (d.includes('thunder')) return '⛈';
    if (d.includes('rain') || d.includes('drizzle')) return '🌧';
    if (d.includes('snow')) return '❄️';
    if (d.includes('fog') || d.includes('mist') || d.includes('haze')) return '🌫';
    if (d.includes('cloud')) return '☁️';
    if (d.includes('clear')) return '☀️';
    return '🌤';
}

function getSuitColor(pct) {
    if (pct >= 80) return '#00e676';
    if (pct >= 60) return '#00bcd4';
    if (pct >= 40) return '#ff9800';
    if (pct >= 20) return '#f57c00';
    return '#f44336';
}

// ============================================================
// Image Upload Handling
// ============================================================

function initDropZone() {
    const zone = document.getElementById('drop-zone');
    const input = document.getElementById('image-input');

    zone.addEventListener('click', () => input.click());

    zone.addEventListener('dragover', (e) => {
        e.preventDefault();
        zone.classList.add('drag-over');
    });

    zone.addEventListener('dragleave', () => zone.classList.remove('drag-over'));

    zone.addEventListener('drop', (e) => {
        e.preventDefault();
        zone.classList.remove('drag-over');
        const file = e.dataTransfer.files[0];
        if (file) handleFileSelected(file);
    });

    input.addEventListener('change', () => {
        if (input.files[0]) handleFileSelected(input.files[0]);
    });
}

function handleFileSelected(file) {
    if (!file.type.startsWith('image/')) {
        toast('Please select an image file', 'error');
        return;
    }
    selectedFile = file;

    const reader = new FileReader();
    reader.onload = (e) => {
        document.getElementById('image-preview').src = e.target.result;
        hide('drop-zone');
        show('image-preview-container');
    };
    reader.readAsDataURL(file);
}

function clearImage() {
    selectedFile = null;
    document.getElementById('image-preview').src = '';
    document.getElementById('image-input').value = '';
    show('drop-zone');
    hide('image-preview-container');
    hide('result-content');
    show('result-placeholder');
}

// ============================================================
// Plant Image Classification
// ============================================================

async function classifyImage() {
    if (!selectedFile) {
        toast('Please select an image first', 'warning');
        return;
    }

    showLoading('🔍 Running CNN analysis...');
    const btn = document.getElementById('classify-btn');
    btn.disabled = true;

    const formData = new FormData();
    formData.append('file', selectedFile);

    try {
        const res = await fetch(`${API}/api/plant/classify?include_explanation=true`, {
            method: 'POST',
            body: formData,
        });

        if (!res.ok) {
            const err = await res.json();
            throw new Error(err.detail || 'Classification failed');
        }

        const json = await res.json();
        lastClassificationResult = json.data; // Store for advisory integration
        renderClassificationResult(json.data);
        toast('✅ Classification complete!', 'success');

        // Re-run advisory with disease context if city is set
        const city = document.getElementById('city-input').value.trim();
        if (city) {
            loadAdvisoryWithPlant(city, selectedFile);
        }

    } catch (err) {
        toast(`❌ ${err.message}`, 'error');
        console.error(err);
    } finally {
        hideLoading();
        btn.disabled = false;
    }
}

function renderClassificationResult(data) {
    hide('result-placeholder');
    show('result-content');

    // Demo mode notice (no TensorFlow)
    let demoBanner = document.getElementById('demo-mode-banner');
    if (data.is_demo_mode) {
        if (!demoBanner) {
            demoBanner = document.createElement('div');
            demoBanner.id = 'demo-mode-banner';
            demoBanner.style.cssText = 'background:rgba(255,152,0,0.1);border:1px solid rgba(255,152,0,0.3);border-radius:8px;padding:8px 12px;font-size:0.78rem;color:#ff9800;margin-bottom:0.75rem';
            demoBanner.innerHTML = '⚠️ <strong>Demo Mode</strong> — TensorFlow not installed. Predictions are illustrative. Run <code>pip install tensorflow</code> for real CNN inference.';
            document.getElementById('result-content').prepend(demoBanner);
        }
    } else if (demoBanner) {
        demoBanner.remove();
    }

    // Plant name & disease
    document.getElementById('res-plant').textContent = data.plant_type || 'Unknown';
    document.getElementById('res-disease').textContent =
        data.is_healthy ? '✅ No disease detected' : `🦠 Disease: ${data.disease_name}`;

    // Health badge
    const badge = document.getElementById('res-health-badge');
    badge.textContent = data.is_healthy ? '✅ Healthy' : '⚠️ Diseased';
    badge.className = `health-badge ${data.is_healthy ? 'healthy' : 'unhealthy'}`;

    // Confidence bar
    const pct = data.confidence_pct || (data.confidence * 100).toFixed(1);
    document.getElementById('res-confidence-pct').textContent = `${pct}%`;
    document.getElementById('res-confidence-fill').style.width = `${pct}%`;

    // Top-3 predictions
    const top3Container = document.getElementById('res-top3');
    top3Container.innerHTML = '';
    (data.top3 || []).forEach((item, i) => {
        const parts = (item.class || '').split('___');
        const label = parts.length > 1 ? `${parts[0].replace(/_/g, ' ')} — ${parts[1].replace(/_/g, ' ')}` : item.class;
        const div = document.createElement('div');
        div.className = 'top3-item';
        div.innerHTML = `
      <span class="top3-class">${i + 1}. ${label}</span>
      <span class="top3-conf">${item.confidence}%</span>
    `;
        top3Container.appendChild(div);
    });

    // Grad-CAM
    if (data.gradcam_image) {
        document.getElementById('gradcam-image').src = data.gradcam_image;
        show('gradcam-section');
    } else {
        hide('gradcam-section');
    }

    // Disease hints
    const hintsList = document.getElementById('hints-list');
    hintsList.innerHTML = '';
    (data.advice_hints || []).forEach(hint => {
        const li = document.createElement('li');
        li.textContent = hint;
        hintsList.appendChild(li);
    });
    if ((data.advice_hints || []).length > 0) show('hints-section');
}

// ============================================================
// Weather Forecast
// ============================================================

async function fetchWeather() {
    const city = document.getElementById('city-input').value.trim();
    if (!city) { toast('Please enter a city name', 'warning'); return; }

    showLoading(`🌤 Fetching 7-day forecast for ${city}...`);

    try {
        const res = await fetch(`${API}/api/weather/forecast?city=${encodeURIComponent(city)}`);
        if (!res.ok) {
            const err = await res.json();
            throw new Error(err.detail || 'Weather fetch failed');
        }
        const json = await res.json();
        currentForecastData = json.data;
        renderWeatherForecast(json.data);
        renderStressPrediction(json.data.stress_prediction);
        toast(`✅ Forecast loaded for ${json.data.city}`, 'success');
        // Auto-load advisory and suitability from weather data
        loadAdvisoryFromWeather(city);
        loadSuitabilityForCity(city);
    } catch (err) {
        toast(`❌ ${err.message}`, 'error');
        console.error(err);
    } finally {
        hideLoading();
    }
}

function renderWeatherForecast(data) {
    const stats = data.stats || {};
    const days = data.forecast_days || [];

    // Overview pills
    document.getElementById('w-temp').textContent = `${stats.temp_avg?.toFixed(1) || '--'}°C`;
    document.getElementById('w-humidity').textContent = `${stats.humidity_avg?.toFixed(0) || '--'}%`;
    document.getElementById('w-rain').textContent = `${stats.rainfall_sum?.toFixed(1) || '--'}mm`;
    document.getElementById('w-wind').textContent = `${stats.wind_speed_avg?.toFixed(1) || '--'}m/s`;
    show('weather-overview');

    // Chart.js forecast chart
    renderForecastChart(days);

    // Daily forecast cards
    const container = document.getElementById('forecast-days');
    container.innerHTML = '';
    days.forEach(day => {
        const dateObj = new Date(day.date + 'T00:00:00');
        const dayName = dateObj.toLocaleDateString('en-US', { weekday: 'short' });
        const dateStr = dateObj.toLocaleDateString('en-US', { month: 'short', day: 'numeric' });
        const icon = getWeatherIcon(day.description);

        const card = document.createElement('div');
        card.className = 'forecast-day';
        card.innerHTML = `
      <div class="fday-date">${dayName}<br/>${dateStr}</div>
      <div class="fday-icon">${icon}</div>
      <div class="fday-temp-max">${day.temp_max}°</div>
      <div class="fday-temp-min">${day.temp_min}°</div>
      <div class="fday-humidity">💧${day.humidity}%</div>
    `;
        container.appendChild(card);
    });
}

function renderForecastChart(days) {
    const labels = days.map(d => {
        const dt = new Date(d.date + 'T00:00:00');
        return dt.toLocaleDateString('en-US', { weekday: 'short', month: 'short', day: 'numeric' });
    });
    const temps_max = days.map(d => d.temp_max);
    const temps_min = days.map(d => d.temp_min);
    const humidity = days.map(d => d.humidity);
    const rainfall = days.map(d => d.rainfall);

    if (forecastChart) forecastChart.destroy();

    const ctx = document.getElementById('forecast-chart').getContext('2d');
    forecastChart = new Chart(ctx, {
        data: {
            labels,
            datasets: [
                {
                    type: 'line',
                    label: 'Max Temp (°C)',
                    data: temps_max,
                    borderColor: '#ff9800',
                    backgroundColor: 'rgba(255,152,0,0.08)',
                    fill: true,
                    tension: 0.4,
                    pointBackgroundColor: '#ff9800',
                    pointRadius: 4,
                    yAxisID: 'y',
                },
                {
                    type: 'line',
                    label: 'Min Temp (°C)',
                    data: temps_min,
                    borderColor: '#00bcd4',
                    backgroundColor: 'rgba(0,188,212,0.05)',
                    fill: false,
                    tension: 0.4,
                    pointBackgroundColor: '#00bcd4',
                    pointRadius: 4,
                    yAxisID: 'y',
                },
                {
                    type: 'line',
                    label: 'Humidity (%)',
                    data: humidity,
                    borderColor: '#9c27b0',
                    backgroundColor: 'transparent',
                    tension: 0.4,
                    borderDash: [5, 3],
                    pointRadius: 3,
                    yAxisID: 'y2',
                },
                {
                    type: 'bar',
                    label: 'Rainfall (mm)',
                    data: rainfall,
                    backgroundColor: 'rgba(0,230,118,0.25)',
                    borderColor: '#00e676',
                    borderWidth: 1,
                    borderRadius: 4,
                    yAxisID: 'y2',
                },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            interaction: { mode: 'index', intersect: false },
            plugins: {
                legend: {
                    labels: {
                        color: '#8892a4',
                        font: { family: 'Inter', size: 11 },
                        boxWidth: 14,
                    },
                },
                tooltip: {
                    backgroundColor: 'rgba(14,21,48,0.97)',
                    borderColor: 'rgba(255,255,255,0.08)',
                    borderWidth: 1,
                    titleColor: '#e8eaf0',
                    bodyColor: '#8892a4',
                    padding: 12,
                },
            },
            scales: {
                x: {
                    ticks: { color: '#8892a4', font: { size: 10 } },
                    grid: { color: 'rgba(255,255,255,0.04)' },
                },
                y: {
                    title: { display: true, text: 'Temperature (°C)', color: '#8892a4', font: { size: 10 } },
                    ticks: { color: '#8892a4', font: { size: 10 } },
                    grid: { color: 'rgba(255,255,255,0.04)' },
                    position: 'left',
                },
                y2: {
                    title: { display: true, text: 'Humidity (%) / Rain (mm)', color: '#8892a4', font: { size: 10 } },
                    ticks: { color: '#8892a4', font: { size: 10 } },
                    grid: { display: false },
                    position: 'right',
                    min: 0,
                    max: 100,
                },
            },
        },
    });
}

// ============================================================
// Stress Prediction
// ============================================================

function renderStressPrediction(stress) {
    if (!stress) return;

    hide('stress-placeholder');
    show('stress-content');

    const score = stress.risk_score || 0;
    const level = stress.stress_level || 'Unknown';
    const proba = stress.probabilities || {};

    // Score display & bar
    document.getElementById('risk-score').textContent = Math.round(score);
    document.getElementById('risk-bar-fill').style.width = `${score}%`;

    // Level badge
    const badge = document.getElementById('stress-level-badge');
    badge.textContent = `${level} Stress`;
    badge.className = `stress-level-badge stress-${level.toLowerCase()}`;

    // Probabilities
    const probLow = proba.Low || 0;
    const probMed = proba.Medium || 0;
    const probHigh = proba.High || 0;
    document.getElementById('proba-low').style.width = `${probLow}%`;
    document.getElementById('proba-med').style.width = `${probMed}%`;
    document.getElementById('proba-high').style.width = `${probHigh}%`;
    document.getElementById('proba-low-pct').textContent = `${probLow}%`;
    document.getElementById('proba-med-pct').textContent = `${probMed}%`;
    document.getElementById('proba-high-pct').textContent = `${probHigh}%`;

    // Explanation
    document.getElementById('stress-explanation').textContent =
        stress.explanation || 'No additional explanation available.';

    // Alert
    if (score >= 80) {
        show('alert-banner');
        toast('🚨 HIGH STRESS RISK detected! Read advisory carefully.', 'error');
    } else {
        hide('alert-banner');
    }
}

// ============================================================
// Advisory — auto-loads from weather data (no image required)
// ============================================================

async function loadAdvisoryFromWeather(city) {
    if (!city) return;
    // If we have a recent plant classification, include it in advisory
    if (selectedFile && lastClassificationResult) {
        return loadAdvisoryWithPlant(city, selectedFile);
    }
    try {
        const formData = new FormData();
        formData.append('city', city);
        const res = await fetch(`${API}/api/advisory/generate`, {
            method: 'POST',
            body: formData,
        });
        if (!res.ok) return;
        const json = await res.json();
        renderAdvisory(json.data?.advisory);
    } catch (err) {
        console.warn('Advisory fetch error:', err);
    }
}

async function loadAdvisoryWithPlant(city, imageFile) {
    /**
     * Loads advisory with BOTH weather AND plant disease context.
     * This makes the advisory disease-aware (disease_specific category shows up).
     */
    try {
        const formData = new FormData();
        formData.append('city', city);
        if (imageFile) formData.append('file', imageFile);
        const res = await fetch(`${API}/api/advisory/generate`, {
            method: 'POST',
            body: formData,
        });
        if (!res.ok) return;
        const json = await res.json();
        const advisory = json.data?.advisory;
        // If advisory doesn't include disease_specific from server-side classification,
        // inject it from our stored lastClassificationResult
        if (advisory && lastClassificationResult && !advisory.categories?.disease_specific?.length) {
            advisory.categories = advisory.categories || {};
            advisory.categories.disease_specific = lastClassificationResult.advice_hints || [];
        }
        // Update summary to mention detected disease
        if (advisory && lastClassificationResult) {
            const plant = lastClassificationResult.plant_type;
            const disease = lastClassificationResult.disease_name;
            const healthy = lastClassificationResult.is_healthy;
            const plantInfo = healthy
                ? `${plant} appears healthy.`
                : `⚠️ ${plant} — ${disease} detected.`;
            const existing = advisory.summary || '';
            advisory.summary = `${plantInfo} ${existing}`;
        }
        renderAdvisory(advisory);
    } catch (err) {
        console.warn('Advisory (with plant) fetch error:', err);
    }
}

async function loadSuitabilityForCity(city) {
    if (!city) return;
    try {
        const res = await fetch(`${API}/api/advisory/suitability?city=${encodeURIComponent(city)}&top_n=3`);
        if (!res.ok) return;
        const json = await res.json();
        if (json.recommendations?.length) renderComplexSuitability(json.recommendations);
    } catch (err) {
        console.warn('Suitability fetch error:', err);
    }
}

async function generateAdvisoryFromWeather(forecastData) {
    // Legacy wrapper kept for compatibility
    const city = document.getElementById('city-input').value.trim();
    await loadAdvisoryFromWeather(city);
}

function renderAdvisory(advisory) {
    if (!advisory) return;

    hide('advisory-placeholder');
    show('advisory-content');

    // Summary
    document.getElementById('advisory-summary').textContent = advisory.summary || '';

    // Categories
    const grid = document.getElementById('advisory-grid');
    grid.innerHTML = '';

    const categories = [
        { key: 'watering', icon: '💧', title: 'Watering Guide', color: '#00bcd4' },
        { key: 'fertilizer', icon: '🌿', title: 'Fertilizer Plan', color: '#00e676' },
        { key: 'disease_prevention', icon: '🛡', title: 'Disease Prevention', color: '#9c27b0' },
        { key: 'general', icon: '📌', title: 'General Tips', color: '#ff9800' },
        { key: 'disease_specific', icon: '🦠', title: 'Disease-Specific Care', color: '#f44336' },
    ];

    categories.forEach(cat => {
        const items = advisory.categories?.[cat.key] || [];
        if (!items.length) return;

        const div = document.createElement('div');
        div.className = 'advisory-category';
        div.innerHTML = `
      <div class="advisory-cat-title" style="color:${cat.color}">
        ${cat.icon} ${cat.title}
      </div>
      <ul class="advisory-cat-items">
        ${items.map(item => `<li>${item}</li>`).join('')}
      </ul>
    `;
        grid.appendChild(div);
    });
}

// ============================================================
// Plant Suitability
// ============================================================

async function renderSuitability(stats) {
    // Kept for compatibility; actual call is loadSuitabilityForCity
    const city = document.getElementById('city-input').value.trim();
    await loadSuitabilityForCity(city);
}

function renderComplexSuitability(recommendations) {
    if (!recommendations?.length) return;

    hide('suitability-placeholder');
    show('suitability-content');

    const grid = document.getElementById('suitability-grid');
    grid.innerHTML = '';

    recommendations.forEach((plant, idx) => {
        const pct = plant.suitability_pct || 0;
        const color = getSuitColor(pct);
        const sub = plant.sub_scores || {};

        const card = document.createElement('div');
        card.className = 'suitability-card-item';
        card.innerHTML = `
      <div class="suit-rank">${idx + 1}</div>
      <div class="suit-name">${plant.name}</div>
      <div class="suit-description">${plant.description || ''}</div>
      <div class="suit-pct-display">
        <div class="suit-pct-num" style="color:${color}">${pct}%</div>
        <div class="suit-pct-label">Suitability Score</div>
      </div>
      <div class="suit-bar">
        <div class="suit-bar-fill" style="width:${pct}%;background:${color}"></div>
      </div>
      <span class="suit-label-badge" style="background:${color}22;color:${color};border:1px solid ${color}44">
        ${plant.suitability_label || ''}
      </span>
      <div style="font-size:0.72rem;color:#4a5568;margin:0.4rem 0 0.25rem">Ideal Conditions</div>
      <div style="font-size:0.73rem;color:#8892a4;margin-bottom:0.5rem">
        🌡 ${plant.ideal_conditions?.temp_range || '--'} &nbsp;|&nbsp;
        💧 ${plant.ideal_conditions?.humidity_range || '--'}
      </div>
      <div style="font-size:0.72rem;color:#4a5568;margin-bottom:0.25rem">Sub-scores</div>
      <div style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:0.5rem">
        ${buildSubScorePill('🌡 Temp', sub.temperature, '#ff9800')}
        ${buildSubScorePill('💧 Humidity', sub.humidity, '#00bcd4')}
        ${buildSubScorePill('🌧 Rainfall', sub.rainfall, '#9c27b0')}
      </div>
      <div class="suit-reasons">
        ${(plant.reasons || []).map(r => `<span>${r}</span>`).join('')}
      </div>
    `;
        grid.appendChild(card);
    });
}

function buildSubScorePill(label, val, color) {
    if (val === undefined) return '';
    return `<span style="background:${color}15;color:${color};border:1px solid ${color}30;
    border-radius:100px;padding:2px 8px;font-size:0.68rem;font-weight:600">
    ${label}: ${val}%</span>`;
}

// ============================================================
// Full Analysis Button (combines classify + weather + advisory)
// ============================================================

async function runFullAnalysis() {
    const city = document.getElementById('city-input').value.trim();
    if (!city) { toast('Enter a city name first', 'warning'); return; }

    showLoading('🔬 Running full analysis...');

    const formData = new FormData();
    formData.append('city', city);
    if (selectedFile) formData.append('file', selectedFile);

    try {
        const res = await fetch(`${API}/api/advisory/generate`, {
            method: 'POST',
            body: formData,
        });
        if (!res.ok) {
            const err = await res.json();
            throw new Error(err.detail || 'Analysis failed');
        }
        const json = await res.json();
        const data = json.data;

        if (data.plant_classification) {
            renderClassificationResult(data.plant_classification);
        }
        if (data.forecast) {
            renderWeatherForecast({ ...data.forecast, forecast_days: data.forecast.days });
        }
        if (data.stress_prediction) {
            renderStressPrediction(data.stress_prediction);
        }
        if (data.advisory) {
            renderAdvisory(data.advisory);
        }
        if (data.plant_recommendations?.length) {
            renderComplexSuitability(data.plant_recommendations);
        }

        toast('✅ Full analysis complete!', 'success');
    } catch (err) {
        toast(`❌ ${err.message}`, 'error');
        console.error(err);
    } finally {
        hideLoading();
    }
}

// ============================================================
// Initialize
// ============================================================

document.addEventListener('DOMContentLoaded', () => {
    initDropZone();

    // Allow Enter key on city input to trigger fetch
    document.getElementById('city-input').addEventListener('keydown', (e) => {
        if (e.key === 'Enter') fetchWeather();
    });

    // Auto-load forecast for default city on startup
    setTimeout(() => {
        fetchWeather();
    }, 600);
});

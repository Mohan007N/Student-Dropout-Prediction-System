/* ============================================================
   DropoutAI — Frontend Script (New Simplified Feature Set)
   ============================================================ */
"use strict";

// ── RANGE ↔ NUMBER SYNC ─────────────────────────────────────────────────────
function syncRange(id, val) {
    document.getElementById(id).value = val;
}
function syncNum(id, val) {
    const r = document.getElementById(id + '_range');
    if (r) r.value = val;
}

// ── NAVBAR SCROLL ───────────────────────────────────────────────────────────
const navbar = document.getElementById('navbar');
window.addEventListener('scroll', () => {
    navbar.classList.toggle('scrolled', window.scrollY > 20);
}, { passive: true });

// ── SCROLL REVEAL ───────────────────────────────────────────────────────────
const revealObserver = new IntersectionObserver((entries) => {
    entries.forEach(e => { if (e.isIntersecting) { e.target.classList.add('revealed'); revealObserver.unobserve(e.target); } });
}, { threshold: 0.1 });
document.querySelectorAll('.scrollReveal').forEach(el => revealObserver.observe(el));

// ── NAV LINK ACTIVE ─────────────────────────────────────────────────────────
const sections = document.querySelectorAll('section[id]');
const navLinks = document.querySelectorAll('.nav-link');
window.addEventListener('scroll', () => {
    let cur = '';
    sections.forEach(s => { if (window.scrollY >= s.offsetTop - 100) cur = s.id; });
    navLinks.forEach(a => {
        const sec = a.dataset.section;
        a.classList.toggle('active', sec === cur);
    });
}, { passive: true });

// ── CHART TABS ──────────────────────────────────────────────────────────────
const chartCaptions = {
    class_distribution: 'Dataset class distribution — Dropout vs Graduate student counts.',
    model_comparison: 'Side-by-side accuracy, precision, recall, and F1 score across all three models.',
    confusion_matrices: 'Confusion matrices showing correct vs. incorrect predictions per class.',
    roc_auc_curves: 'ROC-AUC curves measuring discriminative ability for each model.',
    feature_importance: 'Feature importance scores from Random Forest — key predictors of dropout.',
    shap_summary: 'SHAP values showing feature contributions for Dropout prediction.',
    correlation_heatmap: 'Pearson correlation heatmap of all features in the dataset.'
};

document.querySelectorAll('.chart-tab').forEach(btn => {
    btn.addEventListener('click', () => {
        const chart = btn.dataset.chart;
        document.querySelectorAll('.chart-tab').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        const img = document.getElementById('chart-img');
        img.style.opacity = '0';
        setTimeout(() => {
            img.src = `/static/plots/${chart}.png`;
            img.onload = () => img.style.opacity = '1';
        }, 150);
        document.getElementById('chart-caption').textContent = chartCaptions[chart] || '';
    });
});

// ── COLLECT FORM DATA ────────────────────────────────────────────────────────
function collectFormData() {
    const form = document.getElementById('predict-form');
    const data = {};

    // Student name
    const nameEl = document.getElementById('student_name');
    data['student_name'] = nameEl ? nameEl.value.trim() : '';

    // Number inputs
    ['current_gpa', 'previous_grade', 'attendance_rate', 'age_at_enrollment'].forEach(id => {
        const el = document.getElementById(id);
        data[id] = el ? (parseFloat(el.value) || 0) : 0;
    });

    // Radio inputs
    ['gender', 'family_education', 'single_parent', 'financial_status', 'discipline_level'].forEach(name => {
        const el = form.querySelector(`input[name="${name}"]:checked`);
        data[name] = el ? parseInt(el.value) : 0;
    });

    return data;
}

// ── PREDICT ─────────────────────────────────────────────────────────────────
document.getElementById('predict-btn').addEventListener('click', runPredict);

async function runPredict() {
    const data = collectFormData();
    showLoading(true);

    try {
        const res = await fetch('/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(data)
        });
        const json = await res.json();

        if (json.status === 'success') {
            json._studentName = data['student_name'] || '';
            renderResult(json);
            loadHistory(); // refresh history badge
        } else {
            showError(json.message || 'Prediction failed');
        }
    } catch (err) {
        showError('Network error: ' + err.message);
    } finally {
        showLoading(false);
    }
}

// ── RENDER RESULT ────────────────────────────────────────────────────────────
function renderResult(r) {
    document.getElementById('result-placeholder').classList.add('hidden');
    const content = document.getElementById('result-content');
    content.classList.remove('hidden');

    // Student name banner
    const studentName = r._studentName || 'Unknown Student';
    let nameBanner = document.getElementById('result-student-name');
    if (!nameBanner) {
        nameBanner = document.createElement('div');
        nameBanner.id = 'result-student-name';
        nameBanner.className = 'result-student-name';
        content.insertBefore(nameBanner, content.firstChild);
    }
    nameBanner.innerHTML = `<i class="fas fa-user-graduate"></i> ${studentName}`;

    // Emoji + value
    const emojis = { Dropout: '💔', Graduate: '🎓' };
    document.getElementById('result-emoji').textContent = emojis[r.prediction] || '🎓';
    document.getElementById('result-value').textContent = r.prediction;

    // Risk badge
    const badge = document.getElementById('risk-badge');
    badge.textContent = `${r.risk_level} Risk`;
    badge.style.background = r.risk_color + '22';
    badge.style.color = r.risk_color;
    badge.style.border = `1px solid ${r.risk_color}55`;

    // Result header color
    const colMap = { Dropout: '#e74c3c', Graduate: '#2ecc71' };
    document.getElementById('result-header').style.borderLeftColor = colMap[r.prediction] || '#6C63FF';

    // Risk meter
    document.getElementById('rm-fill').style.width = `${r.dropout_prob}%`;
    document.getElementById('risk-pct').textContent = `${r.dropout_prob.toFixed(1)}%`;
    document.getElementById('risk-pct').style.color = r.risk_color;

    // Probability bars
    const pColors = { Dropout: '#e74c3c', Graduate: '#2ecc71' };
    const pbWrap = document.getElementById('prob-bars');
    pbWrap.innerHTML = '';
    Object.entries(r.probabilities).forEach(([cls, pct]) => {
        pbWrap.insertAdjacentHTML('beforeend', `
      <div class="prob-row">
        <div class="prob-row-head"><span>${cls}</span><strong>${pct}%</strong></div>
        <div class="prob-bar-track">
          <div class="prob-bar-fill" style="width:${pct}%;background:${pColors[cls] || '#6C63FF'}"></div>
        </div>
      </div>`);
    });

    // Top factors
    const fList = document.getElementById('factors-list');
    fList.innerHTML = '';
    const maxScore = Math.max(...r.top_factors.map(f => Math.abs(f.score)));
    r.top_factors.forEach((f, i) => {
        const pct = maxScore > 0 ? (Math.abs(f.score) / maxScore * 100).toFixed(1) : 0;
        const label = friendlyLabel(f.feature);
        fList.insertAdjacentHTML('beforeend', `
      <div class="factor-item">
        <div class="factor-rank">${i + 1}</div>
        <div class="factor-name" title="${f.feature}">${label}</div>
        <div class="factor-bar"><div class="factor-fill" style="width:${pct}%"></div></div>
        <div class="factor-score">${Math.abs(f.score).toFixed(4)}</div>
      </div>`);
    });

    // Recommendation
    const recs = {
        High: '⚠️ <strong>High dropout risk detected.</strong> Recommend immediate academic counselling, financial aid review, and peer support program enrollment.',
        Medium: '⚡ <strong>Moderate dropout risk.</strong> Consider scheduling a check-in with an academic advisor and reviewing workload management.',
        Low: '✅ <strong>Low dropout risk.</strong> Student appears academically stable. Continue monitoring and encourage enrichment program participation.'
    };
    document.getElementById('recommendation').innerHTML = recs[r.risk_level] || '';

    // Scroll
    document.getElementById('result-panel').scrollIntoView({ behavior: 'smooth', block: 'center' });
    showToast('✓ Prediction saved to history');
}

// ── FRIENDLY LABELS ──────────────────────────────────────────────────────────
function friendlyLabel(key) {
    const map = {
        current_gpa: 'Current GPA',
        previous_grade: 'Previous Grade',
        attendance_rate: 'Attendance Rate',
        family_education: 'Family Education',
        single_parent: 'Single Parent',
        financial_status: 'Financial Status',
        age_at_enrollment: 'Age at Enrollment',
        gender: 'Gender',
        discipline_level: 'Discipline Level'
    };
    return map[key] || key;
}

function showLoading(show) {
    const overlay = document.getElementById('loading-overlay');
    overlay.classList.toggle('hidden', !show);
    if (show) {
        document.getElementById('result-placeholder').classList.add('hidden');
        document.getElementById('result-content').classList.add('hidden');
    }
}

function showError(msg) {
    const content = document.getElementById('result-content');
    document.getElementById('result-placeholder').classList.add('hidden');
    content.classList.remove('hidden');
    content.innerHTML = `<div style="color:#e74c3c;padding:2rem;text-align:center">
    <i class="fas fa-exclamation-triangle" style="font-size:2.5rem;display:block;margin-bottom:1rem;opacity:.8"></i>
    <strong>Prediction Error</strong><br/><small style="color:#8892a4;">${msg}</small></div>`;
}

function resetForm() {
    // Clear student name
    const nameEl = document.getElementById('student_name');
    if (nameEl) nameEl.value = '';

    // Reset ranges
    ['current_gpa', 'previous_grade'].forEach(id => {
        document.getElementById(id).value = 5;
        const r = document.getElementById(id + '_range');
        if (r) r.value = 5;
    });
    document.getElementById('attendance_rate').value = 75;
    const ar = document.getElementById('attendance_rate_range');
    if (ar) ar.value = 75;
    document.getElementById('age_at_enrollment').value = 20;
    const agr = document.getElementById('age_at_enrollment_range');
    if (agr) agr.value = 20;

    // Reset radios to first option
    ['gender', 'family_education', 'single_parent', 'financial_status', 'discipline_level'].forEach(name => {
        const first = document.querySelector(`input[name="${name}"]`);
        if (first) first.checked = true;
    });

    document.getElementById('result-placeholder').classList.remove('hidden');
    document.getElementById('result-content').classList.add('hidden');
}

// ── LOAD SAMPLE ──────────────────────────────────────────────────────────────
function loadSample() {
    // At-risk sample
    document.getElementById('current_gpa').value = 3.2;
    document.getElementById('current_gpa_range').value = 3.2;
    document.getElementById('previous_grade').value = 4.0;
    document.getElementById('previous_grade_range').value = 4.0;
    document.getElementById('attendance_rate').value = 45;
    document.getElementById('attendance_rate_range').value = 45;
    document.getElementById('age_at_enrollment').value = 24;
    document.getElementById('age_at_enrollment_range').value = 24;

    // Set radios
    setRadio('gender', '1');
    setRadio('family_education', '0');
    setRadio('single_parent', '1');
    setRadio('financial_status', '0');
    setRadio('discipline_level', '0');

    showToast('📋 At-risk sample loaded');
}

function setRadio(name, value) {
    const el = document.querySelector(`input[name="${name}"][value="${value}"]`);
    if (el) el.checked = true;
}

// ── TOAST ────────────────────────────────────────────────────────────────────
function showToast(msg) {
    const t = document.getElementById('toast');
    t.textContent = msg;
    t.classList.add('show');
    clearTimeout(t._timer);
    t._timer = setTimeout(() => t.classList.remove('show'), 3000);
}

// ── HISTORY ──────────────────────────────────────────────────────────────────
const histBtn = document.getElementById('history-toggle-btn');
const histSidebar = document.getElementById('history-sidebar');
const histOverlay = document.getElementById('history-overlay');
const histCountEl = document.getElementById('history-count');

histBtn.addEventListener('click', () => {
    histSidebar.classList.toggle('open');
    histOverlay.classList.toggle('open');
    if (histSidebar.classList.contains('open')) loadHistory();
});

function closeHistory() {
    histSidebar.classList.remove('open');
    histOverlay.classList.remove('open');
}

async function loadHistory() {
    try {
        const res = await fetch('/history');
        const data = await res.json();
        if (data.status !== 'ok') return;

        const items = data.history || [];
        const count = items.length;

        // Update badge
        if (count > 0) {
            histCountEl.style.display = 'flex';
            histCountEl.textContent = count > 9 ? '9+' : count;
        } else {
            histCountEl.style.display = 'none';
        }

        // Render list
        const list = document.getElementById('history-list');
        if (items.length === 0) {
            list.innerHTML = `<div class="history-empty"><i class="fas fa-clock"></i><p>No predictions yet</p></div>`;
            return;
        }

        list.innerHTML = '';
        items.forEach(item => {
            const r = item.result;
            const riskBg = riskBgColor(r.risk_level);
            const el = document.createElement('div');
            el.className = 'history-item';
            const sName = item.inputs.student_name ? item.inputs.student_name : 'Unknown Student';
            el.innerHTML = `
        <div class="hi-name"><i class="fas fa-user-graduate"></i> ${sName}</div>
        <div class="hi-top">
          <span class="hi-prediction ${r.prediction}">${r.prediction === 'Dropout' ? '💔' : '🎓'} ${r.prediction}</span>
          <span class="hi-risk" style="background:${riskBg.bg};color:${riskBg.color}">${r.risk_level} Risk</span>
        </div>
        <div class="hi-time"><i class="far fa-clock"></i> ${item.timestamp}</div>
        <div class="hi-details">
          <span class="hi-chip">GPA: ${item.inputs.current_gpa}</span>
          <span class="hi-chip">Attend: ${item.inputs.attendance_rate}%</span>
          <span class="hi-chip">Risk: ${r.dropout_prob}%</span>
        </div>`;
            list.appendChild(el);
        });
    } catch (e) {
        console.warn('History load failed', e);
    }
}

function riskBgColor(level) {
    if (level === 'High') return { bg: 'rgba(231,76,60,.2)', color: '#e74c3c' };
    if (level === 'Medium') return { bg: 'rgba(243,156,18,.2)', color: '#f39c12' };
    return { bg: 'rgba(46,204,113,.2)', color: '#2ecc71' };
}

async function clearHistory() {
    if (!confirm('Clear all prediction history?')) return;
    await fetch('/history/clear', { method: 'POST' });
    loadHistory();
    showToast('🗑️ History cleared');
}

// Load on start
loadHistory();

// ── COUNTER ANIMATION ────────────────────────────────────────────────────────
function animateCounter(el) {
    const target = parseInt(el.dataset.target, 10);
    const duration = 1800;
    const step = target / (duration / 16);
    let current = 0;
    const timer = setInterval(() => {
        current = Math.min(current + step, target);
        el.textContent = Math.floor(current).toLocaleString('en-IN');
        if (current >= target) clearInterval(timer);
    }, 16);
}

const counterObserver = new IntersectionObserver((entries) => {
    entries.forEach(e => {
        if (e.isIntersecting) {
            animateCounter(e.target);
            counterObserver.unobserve(e.target);
        }
    });
}, { threshold: 0.5 });

document.querySelectorAll('.cs-num[data-target]').forEach(el => counterObserver.observe(el));


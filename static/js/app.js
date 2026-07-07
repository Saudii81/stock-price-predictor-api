document.addEventListener('DOMContentLoaded', function () {
    const form = document.getElementById('predictionForm');
    const predictBtn = document.getElementById('predictBtn');
    const btnText = document.getElementById('btnText');
    const btnSpinner = document.getElementById('btnSpinner');
    const resultSection = document.getElementById('resultSection');
    const placeholderSection = document.getElementById('placeholderSection');
    const sampleBtn = document.getElementById('sampleBtn');

    const SAMPLE_DATA = {
        sentiment: -0.8627,
        sentiment_pos: 0.102,
        sentiment_neu: 0.746,
        sentiment_neg: 0.152,
        Open: 3953.22,
        High: 4028.57,
        Low: 3929.37,
        Close: 4018.88,
        Volume: 21200.0,
        SMA_5: 4099.686,
        SMA_10: 4078.185,
        EMA_5: 4073.475339062618,
        EMA_10: 4095.930244672378,
        MACD: -38.27433751089848,
        RSI: 28.270803060277657,
        OBV: -84180800.0
    };

    sampleBtn.addEventListener('click', function () {
        for (const [name, value] of Object.entries(SAMPLE_DATA)) {
            const input = form.querySelector(`[name="${name}"]`);
            if (input) input.value = value;
        }
    });

    form.addEventListener('submit', async function (e) {
        e.preventDefault();

        if (!form.checkValidity()) {
            form.classList.add('was-validated');
            return;
        }

        setLoading(true);
        clearAlerts();

        const formData = new FormData(form);
        const payload = {};
        for (const [key, value] of formData.entries()) {
            payload[key] = parseFloat(value);
        }

        try {
            const response = await fetch('/api/v1/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });

            if (!response.ok) {
                const errorData = await response.json().catch(() => ({}));
                throw new Error(errorData.detail || `Server error: ${response.status}`);
            }

            const result = await response.json();
            displayResult(result);

        } catch (err) {
            showAlert('danger', err.message || 'Prediction failed. Please try again.');
        } finally {
            setLoading(false);
        }
    });

    function setLoading(loading) {
        predictBtn.disabled = loading;
        if (loading) {
            btnText.textContent = 'Predicting...';
            btnSpinner.classList.remove('d-none');
        } else {
            btnText.textContent = 'Predict Stock Direction';
            btnSpinner.classList.add('d-none');
        }
    }

    function displayResult(data) {
        placeholderSection.classList.add('d-none');
        resultSection.classList.remove('d-none');

        const isUp = data.direction === 'UP';

        const badge = document.getElementById('directionBadge');
        badge.className = 'direction-badge ' + (isUp ? 'up' : 'down');

        const icon = document.getElementById('directionIcon');
        icon.className = 'bi ' + (isUp ? 'bi-arrow-up-circle-fill' : 'bi-arrow-down-circle-fill');

        document.getElementById('directionText').textContent = data.direction;
        document.getElementById('predictedPrice').textContent = '$' + data.predicted_price.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
        document.getElementById('confidence').textContent = (data.confidence * 100).toFixed(1) + '%';
        document.getElementById('lstmPrice').textContent = '$' + data.lstm_predicted_close.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });

        const ts = new Date(data.timestamp);
        document.getElementById('timestamp').textContent = ts.toLocaleString();

        const ec = data.ensemble_components;
        setBadge('lrBadge', ec.logistic_regression);
        setBadge('svcBadge', ec.svc);
        setBadge('ensembleBadge', ec.ensemble_vote);

        showAlert('success', 'Prediction completed successfully.');
    }

    function setBadge(id, value) {
        const el = document.getElementById(id);
        el.textContent = value === 1 ? 'U' : 'D';
        el.className = 'ensemble-badge ' + (value === 1 ? 'up' : 'down');
    }

    function showAlert(type, message) {
        clearAlerts();
        const alertDiv = document.createElement('div');
        alertDiv.className = 'alert alert-' + type + ' alert-dismissible fade show alert-toast';
        alertDiv.setAttribute('role', 'alert');
        alertDiv.innerHTML = `
            ${message}
            <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
        `;
        document.body.appendChild(alertDiv);
        setTimeout(() => { alertDiv.remove(); }, 5000);
    }

    function clearAlerts() {
        document.querySelectorAll('.alert-toast').forEach(el => el.remove());
    }
});

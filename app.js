const API_URL = ""; // Relative path

// Handle Form Submission
document.getElementById('bridgeForm').addEventListener('submit', async (e) => {
    e.preventDefault();

    // Get values
    const yearReconVal = document.getElementById('year_reconstructed').value;
    const data = {
        year_built: parseInt(document.getElementById('year_built').value),
        year_reconstructed: yearReconVal ? parseInt(yearReconVal) : 0,
        daily_traffic: parseFloat(document.getElementById('daily_traffic').value),
        lanes_on: parseInt(document.getElementById('lanes_on').value),
        structure_length: parseFloat(document.getElementById('structure_length').value),
        roadway_width: parseFloat(document.getElementById('roadway_width').value)
    };

    // Show loader
    const btn = document.getElementById('analyzeBtn');
    const btnText = btn.querySelector('.btn-text');
    const loader = document.getElementById('loader');

    btnText.style.display = 'none';
    loader.style.display = 'block';

    try {
        const response = await fetch(`${API_URL}/predict`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(data)
        });

        const result = await response.json();

        if (response.ok) {
            displayResult(result.condition);
        } else {
            alert("Error analyzing bridge: " + result.detail);
        }
    } catch (err) {
        alert("Failed to connect to server.");
        console.error(err);
    } finally {
        btnText.style.display = 'block';
        loader.style.display = 'none';
    }
});

function displayResult(condition) {
    const card = document.getElementById('result-card');
    const text = document.getElementById('conditionText');
    const icon = document.getElementById('statusIcon');
    const rec = document.getElementById('recommendationText');

    card.classList.remove('hidden');
    icon.className = 'status-icon'; // reset

    if (condition === 'Good') {
        text.innerText = "Condition: GOOD";
        icon.innerText = "✅";
        icon.classList.add('status-good');
        rec.innerText = "This bridge appears to be in good structural condition. Routine maintenance is recommended.";
    } else if (condition === 'Fair') {
        text.innerText = "Condition: FAIR";
        icon.innerText = "⚠️";
        icon.classList.add('status-fair');
        rec.innerText = "Minor deterioration detected. The bridge is safe but should be scheduled for inspection/repairs.";
    } else {
        text.innerText = "Condition: POOR";
        icon.innerText = "🛑";
        icon.classList.add('status-poor');
        rec.innerText = "Significant deterioration. Immediate inspection by a qualified engineer is strongly advised.";
    }

    // Scroll to result
    card.scrollIntoView({ behavior: 'smooth' });
}

function resetApp() {
    document.getElementById('result-card').classList.add('hidden');
    document.getElementById('bridgeForm').reset();
}

// Handle Authorities
function findAuthorities() {
    if (!navigator.geolocation) {
        alert("Geolocation is not supported by your browser.");
        return;
    }

    const btn = document.querySelector('.btn-secondary');
    const originalText = btn.innerText;
    btn.innerText = "Locating...";

    navigator.geolocation.getCurrentPosition(async (position) => {
        const lat = position.coords.latitude;
        const lon = position.coords.longitude;

        try {
            const response = await fetch(`${API_URL}/authorities?lat=${lat}&lon=${lon}`);
            const data = await response.json();

            document.getElementById('authoritiesResult').classList.remove('hidden');
            const link = document.getElementById('authLink');
            link.href = data.search_url;

        } catch (err) {
            alert("Error fetching authorities info.");
        } finally {
            btn.innerText = originalText;
        }
    }, (err) => {
        alert("Unable to retrieve your location.");
        btn.innerText = originalText;
        console.error(err);
    });
}

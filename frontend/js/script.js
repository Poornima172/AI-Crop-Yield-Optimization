
// ==================================================
// AGRIVISION AI - FRONTEND
// ==================================================


// ==================================================
// 1. SIDEBAR NAVIGATION
// ==================================================

const navItems = document.querySelectorAll(".nav-item");
const pages = document.querySelectorAll(".page-section");
const pageTitle = document.getElementById("pageTitle");
const sidebar = document.getElementById("sidebar");

function showPage(pageId) {
    pages.forEach(page => page.classList.remove("active"));
    navItems.forEach(item => item.classList.remove("active"));

    const selectedPage = document.getElementById(pageId);
    if (!selectedPage) return;

    selectedPage.classList.add("active");

    const selectedNav = document.querySelector(
        `.nav-item[data-page="${pageId}"]`
    );

    if (selectedNav) {
        selectedNav.classList.add("active");

        if (pageTitle) {
            pageTitle.textContent = selectedNav.textContent.trim();
        }
    }

    if (pageId === "history") {
        renderPredictionHistory();
    }

    sidebar?.classList.remove("open");
}

navItems.forEach(item => {
    item.addEventListener("click", () => {
        showPage(item.dataset.page);
    });
});

document.querySelectorAll("[data-go]").forEach(button => {
    button.addEventListener("click", () => {
        showPage(button.dataset.go);
    });
});

document.getElementById("mobileMenu")?.addEventListener("click", () => {
    sidebar?.classList.toggle("open");
});


// ==================================================
// 2. PREDICTION HISTORY
// ==================================================

const HISTORY_STORAGE_KEY = "agrivision_prediction_history";

function getPredictionHistory() {
    try {
        return JSON.parse(
            localStorage.getItem(HISTORY_STORAGE_KEY) || "[]"
        );
    } catch (error) {
        console.error(error);
        return [];
    }
}

function formatNumber(value) {
    return new Intl.NumberFormat("en-IN", {
        maximumFractionDigits: 2
    }).format(Number(value));
}

function updatePredictionCount() {
    const element = document.getElementById("predictionCount");

    if (element) {
        element.textContent = getPredictionHistory().length;
    }
}

function renderPredictionHistory() {
    const body = document.getElementById("historyTableBody");
    const message = document.getElementById("historyMessage");

    if (!body || !message) return;

    const history = getPredictionHistory();

    body.replaceChildren();

    if (history.length === 0) {
        const row = document.createElement("tr");
        const cell = document.createElement("td");

        cell.colSpan = 8;
        cell.className = "history-empty";
        cell.textContent = "No prediction records available yet.";

        row.appendChild(cell);
        body.appendChild(row);

        message.textContent = "No saved predictions yet.";

        updatePredictionCount();
        return;
    }

    history.forEach(record => {
        const row = document.createElement("tr");
        const date = new Date(record.createdAt);

        const dateText = isNaN(date.getTime())
            ? "Unknown"
            : date.toLocaleString("en-IN");

        const values = [
            dateText,
            record.crop,
            `${record.district}, ${record.state}`,
            record.season,
            record.year,
            formatNumber(record.area),
            formatNumber(record.yield),
            formatNumber(record.production)
        ];

        values.forEach(value => {
            const cell = document.createElement("td");
            cell.textContent = value ?? "";
            row.appendChild(cell);
        });

        body.appendChild(row);
    });

    message.textContent =
        `${history.length} prediction record(s) saved in this browser.`;

    updatePredictionCount();
}

function savePredictionToHistory(record) {
    const history = getPredictionHistory();

    history.unshift(record);

    localStorage.setItem(
        HISTORY_STORAGE_KEY,
        JSON.stringify(history.slice(0, 100))
    );

    renderPredictionHistory();
}

document.getElementById("clearHistory")?.addEventListener("click", () => {
    if (getPredictionHistory().length === 0) {
        const message = document.getElementById("historyMessage");

        if (message) {
            message.textContent = "There is no history to clear.";
        }

        return;
    }

    if (!confirm("Are you sure you want to delete all prediction records?")) {
        return;
    }

    localStorage.removeItem(HISTORY_STORAGE_KEY);

    renderPredictionHistory();

    const message = document.getElementById("historyMessage");

    if (message) {
        message.textContent = "All prediction history has been cleared.";
    }
});


// ==================================================
// 3. BACKEND CONNECTION
// ==================================================

async function checkBackend() {
    const status = document.getElementById("mlStatus");

    try {
        const response = await fetch("/api/health");

        if (!response.ok) {
            throw new Error("Backend unavailable");
        }

        const data = await response.json();

        console.log("Backend connected:", data.message);

        if (status) {
            status.textContent = "Online";
        }

    } catch (error) {
        console.error(error);

        if (status) {
            status.textContent = "Offline";
        }
    }
}

checkBackend();


// ==================================================
// 4. LOAD PREDICTION OPTIONS
// ==================================================

const stateSelect = document.getElementById("state");
const districtSelect = document.getElementById("district");
const cropSelect = document.getElementById("crop");
const seasonSelect = document.getElementById("season");
const yearInput = document.getElementById("year_start");

let districtsByState = {};

function populateSelect(element, values, placeholder) {
    if (!element) return;

    element.replaceChildren();

    const first = document.createElement("option");

    first.value = "";
    first.textContent = placeholder;

    element.appendChild(first);

    (Array.isArray(values) ? values : []).forEach(value => {
        const option = document.createElement("option");

        option.value = value;
        option.textContent = value;

        element.appendChild(option);
    });
}

async function loadPredictionOptions() {
    const message = document.getElementById("predictionMessage");

    try {
        const response = await fetch("/api/options");

        if (!response.ok) {
            throw new Error("Unable to load prediction options.");
        }

        const data = await response.json();

        districtsByState = data.districts_by_state || {};

        populateSelect(stateSelect, data.states, "Select state");
        populateSelect(cropSelect, data.crops, "Select crop");
        populateSelect(seasonSelect, data.seasons, "Select season");

        if (yearInput) {
            yearInput.min = data.year_min;
            yearInput.max = data.year_max;
            yearInput.value = data.year_max;
        }

        if (message) {
            message.textContent = "Prediction options loaded successfully.";
        }

    } catch (error) {
        console.error(error);

        if (message) {
            message.textContent =
                "Could not load options. Please check whether Flask is running.";
        }
    }
}

stateSelect?.addEventListener("change", () => {
    const districts = districtsByState[stateSelect.value] || [];

    populateSelect(
        districtSelect,
        districts,
        "Select district"
    );

    if (districtSelect) {
        districtSelect.disabled = districts.length === 0;
    }
});

loadPredictionOptions();


// ==================================================
// 5. CROP RECOMMENDATIONS
// ==================================================

const recommendationState = document.getElementById("recommendationState");
const recommendationDistrict = document.getElementById("recommendationDistrict");
const recommendationSeason = document.getElementById("recommendationSeason");
const recommendationButton = document.getElementById("getRecommendations");
const recommendationMessage = document.getElementById("recommendationMessage");
const recommendationResults = document.getElementById("recommendationResults");

let recommendationDistrictsByState = {};

async function loadRecommendationOptions() {
    if (
        !recommendationState ||
        !recommendationDistrict ||
        !recommendationSeason
    ) {
        return;
    }

    try {
        const response = await fetch("/api/options");

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.message || "Could not load options.");
        }

        recommendationDistrictsByState =
            data.districts_by_state || {};

        populateSelect(
            recommendationState,
            data.states || [],
            "Select state"
        );

        populateSelect(
            recommendationSeason,
            data.seasons || [],
            "Select season"
        );

        populateSelect(
            recommendationDistrict,
            [],
            "Select state first"
        );

        recommendationDistrict.disabled = true;

    } catch (error) {
        console.error("Recommendation options error:", error);

        if (recommendationMessage) {
            recommendationMessage.textContent =
                "Unable to load location options. Please check the backend.";
        }
    }
}

recommendationState?.addEventListener("change", () => {
    const selectedState = recommendationState.value;

    const districts =
        recommendationDistrictsByState[selectedState] || [];

    populateSelect(
        recommendationDistrict,
        districts,
        "Select district"
    );

    if (recommendationDistrict) {
        recommendationDistrict.disabled = districts.length === 0;
    }
});

function displayCropRecommendations(recommendations) {
    if (!recommendationResults || !recommendationMessage) return;

    recommendationResults.replaceChildren();

    if (!recommendations || recommendations.length === 0) {
        recommendationMessage.textContent =
            "No historical recommendations were found for this selection.";

        return;
    }

    recommendationMessage.textContent =
        "Historical crop performance results:";

    recommendations.forEach((item, index) => {
        const card = document.createElement("div");

        card.className = "panel recommendation-card";

        const heading = document.createElement("h3");

        heading.textContent = `${index + 1}. ${item.crop}`;

        const median = document.createElement("p");

        median.textContent =
            `Historical median yield: ${formatNumber(item.historical_median_yield)} tonnes/hectare`;

        const average = document.createElement("p");

        average.textContent =
            `Historical average yield: ${formatNumber(item.historical_average_yield)} tonnes/hectare`;

        const records = document.createElement("p");

        records.textContent =
            `Historical records: ${item.historical_records ?? item.record_count ?? "N/A"}`;

        const years = document.createElement("p");

        years.textContent =
            `Data period: ${item.first_year}–${item.last_year}`;

        card.append(
            heading,
            median,
            average,
            records,
            years
        );

        recommendationResults.appendChild(card);
    });
}

recommendationButton?.addEventListener("click", async () => {
    if (
        !recommendationState ||
        !recommendationDistrict ||
        !recommendationSeason
    ) {
        return;
    }

    const state = recommendationState.value;
    const district = recommendationDistrict.value;
    const season = recommendationSeason.value;

    if (!state || !district || !season) {
        if (recommendationMessage) {
            recommendationMessage.textContent =
                "Please select state, district and season.";
        }

        return;
    }

    recommendationButton.disabled = true;
    recommendationButton.textContent = "Loading...";

    if (recommendationMessage) {
        recommendationMessage.textContent =
            "Finding historical crop performance...";
    }

    recommendationResults?.replaceChildren();

    try {
        const params = new URLSearchParams({
            state,
            district,
            season
        });

        const response = await fetch(
            `/api/recommendations?${params.toString()}`
        );

        const data = await response.json();

        if (!response.ok || data.status !== "success") {
            throw new Error(
                data.message || "Could not get recommendations."
            );
        }

        displayCropRecommendations(data.recommendations);

    } catch (error) {
        if (recommendationMessage) {
            recommendationMessage.textContent =
                error.message || "Something went wrong. Please try again.";
        }

        console.error("Crop recommendation error:", error);

    } finally {
        recommendationButton.disabled = false;

        recommendationButton.textContent =
            "Get Crop Recommendations";
    }
});

loadRecommendationOptions();


// ==================================================
// 6. CROP YIELD PREDICTION
// ==================================================

const predictionForm = document.getElementById("predictionForm");
const predictionMessage = document.getElementById("predictionMessage");
const predictionResult = document.getElementById("predictionResult");
const predictButton = document.getElementById("predictButton");

predictionForm?.addEventListener("submit", async event => {
    event.preventDefault();

    if (predictionResult) {
        predictionResult.hidden = true;
    }

    if (predictionMessage) {
        predictionMessage.textContent = "Generating prediction...";
    }

    if (predictButton) {
        predictButton.disabled = true;
        predictButton.textContent = "Please wait...";
    }

    const payload = {
        state: stateSelect.value,
        district: districtSelect.value,
        crop: cropSelect.value,
        season: seasonSelect.value,
        year_start: Number(yearInput.value),
        area: Number(document.getElementById("area").value)
    };

    try {
        const response = await fetch("/api/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(payload)
        });

        const data = await response.json();

        if (!response.ok || data.status !== "success") {
            throw new Error(data.message || "Prediction failed.");
        }

        const result = data.prediction;
        const info = data.model_information;

        predictionResult.textContent =
            "PREDICTION RESULT\n\n" +
            "Crop: " + result.crop + "\n" +
            "Location: " + result.district + ", " + result.state + "\n" +
            "Season: " + result.season + "\n" +
            "Agricultural year: " + result.year + "\n" +
            "Land area: " + formatNumber(result.area_hectares) +
            " hectares\n\n" +
            "Estimated yield: " +
            formatNumber(result.predicted_yield_tonnes_per_hectare) +
            " tonnes/hectare\n\n" +
            "Estimated total production: " +
            formatNumber(result.estimated_production_tonnes) +
            " tonnes\n\n" +
            "Model: " + info.algorithm + "\n" +
            "Historical dataset: " + info.dataset_years + "\n\n" +
            "Important: " + info.warning;

        predictionResult.hidden = false;

        if (predictionMessage) {
            predictionMessage.textContent = data.message;
        }

        const historyRecord = {
            createdAt: new Date().toISOString(),
            state: result.state,
            district: result.district,
            crop: result.crop,
            season: result.season,
            year: result.year,
            area: result.area_hectares,
            yield: result.predicted_yield_tonnes_per_hectare,
            production: result.estimated_production_tonnes
        };

        try {
            savePredictionToHistory(historyRecord);

            if (predictionMessage) {
                predictionMessage.textContent =
                    data.message + " Prediction saved to history.";
            }

        } catch (storageError) {
            console.error(storageError);

            if (predictionMessage) {
                predictionMessage.textContent =
                    data.message + " Warning: browser could not save history.";
            }
        }

    } catch (error) {
        if (predictionMessage) {
            predictionMessage.textContent = error.message;
        }

        console.error("Prediction error:", error);

    } finally {
        if (predictButton) {
            predictButton.disabled = false;
            predictButton.textContent = "Generate Yield Prediction";
        }
    }
});


// ==================================================
// 7. SOIL IMAGE PREVIEW AND ANALYSIS
// ==================================================

const soilImage = document.getElementById("soilImage");
const soilFileName = document.getElementById("soilFileName");
const soilPreview = document.getElementById("soilPreview");
const soilAnalyze = document.getElementById("soilAnalyze");
const soilMessage = document.getElementById("soilMessage");

let selectedSoilImage = null;
let soilPreviewURL = null;

soilImage?.addEventListener("change", () => {
    const file = soilImage.files[0];

    selectedSoilImage = null;

    if (soilPreviewURL) {
        URL.revokeObjectURL(soilPreviewURL);
        soilPreviewURL = null;
    }

    soilPreview?.replaceChildren();

    if (soilMessage) {
        soilMessage.textContent = "";
    }

    if (!file) return;

    if (!["image/jpeg", "image/png"].includes(file.type)) {
        if (soilFileName) {
            soilFileName.textContent =
                "Please select a JPG or PNG image.";
        }

        soilImage.value = "";
        return;
    }

    if (file.size > 5 * 1024 * 1024) {
        if (soilFileName) {
            soilFileName.textContent =
                "Image must be smaller than 5 MB.";
        }

        soilImage.value = "";
        return;
    }

    selectedSoilImage = file;

    if (soilFileName) {
        soilFileName.textContent = "Selected: " + file.name;
    }

    soilPreviewURL = URL.createObjectURL(file);

    const image = document.createElement("img");

    image.src = soilPreviewURL;
    image.alt = "Selected soil photograph";
    image.style.width = "100%";
    image.style.maxWidth = "300px";
    image.style.marginTop = "15px";
    image.style.borderRadius = "12px";

    soilPreview?.appendChild(image);
});

function displaySoilAnalysis(data) {
    if (!soilMessage) return;

    const analysis = data.analysis;

    soilMessage.replaceChildren();

    const container = document.createElement("div");

    container.className = "soil-analysis-result";

    function addHeading(text) {
        const heading = document.createElement("h3");

        heading.textContent = text;

        container.appendChild(heading);
    }

    function addResult(label, value) {
        const paragraph = document.createElement("p");
        const strong = document.createElement("strong");

        strong.textContent = label + ": ";

        paragraph.appendChild(strong);
        paragraph.appendChild(
            document.createTextNode(String(value))
        );

        container.appendChild(paragraph);
    }

    addHeading("Soil Image Analysis Results");

    addResult("Status", "Analysis completed successfully");
    addResult("Colour Observation", analysis.colour_observation);
    addResult("Colour Variation", analysis.colour_variation);

    addResult(
        "Image Dimensions",
        `${analysis.image_width} × ${analysis.image_height} pixels`
    );

    addResult("Brightness", analysis.brightness);
    addResult("Saturation", analysis.saturation);

    addHeading("Average RGB Values");

    addResult("Red", analysis.average_rgb.red);
    addResult("Green", analysis.average_rgb.green);
    addResult("Blue", analysis.average_rgb.blue);

    addHeading("Important Limitation");

    const limitation = document.createElement("p");

    limitation.textContent = data.limitations;

    container.appendChild(limitation);

    soilMessage.appendChild(container);
}

soilAnalyze?.addEventListener("click", async () => {
    if (!selectedSoilImage) {
        if (soilMessage) {
            soilMessage.textContent =
                "Please upload a soil image first.";
        }

        return;
    }

    const formData = new FormData();

    formData.append("image", selectedSoilImage);

    soilAnalyze.disabled = true;
    soilAnalyze.textContent = "Analyzing...";

    if (soilMessage) {
        soilMessage.textContent =
            "Analyzing your soil image. Please wait...";
    }

    try {
        const response = await fetch("/api/soil/analyze", {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (!response.ok || data.status !== "success") {
            throw new Error(data.message || "Soil analysis failed.");
        }

        displaySoilAnalysis(data);

        console.log("Soil analysis successful:", data);

    } catch (error) {
        if (soilMessage) {
            soilMessage.textContent = "Error: " + error.message;
        }

        console.error("Soil analysis error:", error);

    } finally {
        soilAnalyze.disabled = false;
        soilAnalyze.textContent = "Analyze Soil";
    }
});


// ==================================================
// 8. LIVE WEATHER API
// ==================================================

const weatherSearch = document.getElementById("weatherSearch");
const cityInput = document.getElementById("city");
const weatherResult = document.getElementById("weatherResult");

if (weatherSearch && cityInput && weatherResult) {
    weatherSearch.addEventListener("click", async () => {
        const city = cityInput.value.trim();

        if (!city) {
            weatherResult.textContent =
                "Please enter a city name.";

            return;
        }

        weatherSearch.disabled = true;
        weatherSearch.textContent = "Getting Weather...";

        weatherResult.textContent =
            "Fetching live weather information...";

        try {
            const response = await fetch(
                `/api/weather?city=${encodeURIComponent(city)}`
            );

            const data = await response.json();

            if (!response.ok || data.status !== "success") {
                throw new Error(
                    data.message || "Unable to fetch weather."
                );
            }

            weatherResult.replaceChildren();

            const card = document.createElement("div");

            card.className = "weather-card";

            const heading = document.createElement("h3");

            heading.textContent = `${data.city}, ${data.country}`;

            const icon = document.createElement("img");

            icon.src =
                `https://openweathermap.org/img/wn/${encodeURIComponent(data.icon)}@2x.png`;

            icon.alt = data.description;

            const temperature = document.createElement("h2");

            temperature.textContent = `${data.temperature_c} °C`;

            const description = document.createElement("p");

            description.textContent = data.description;

            const feelsLike = document.createElement("p");

            feelsLike.textContent = `Feels Like: ${data.feels_like_c} °C`;

            const humidity = document.createElement("p");

            humidity.textContent = `Humidity: ${data.humidity_percent}%`;

            const wind = document.createElement("p");

            wind.textContent = `Wind Speed: ${data.wind_speed_mps} m/s`;

            card.append(
                heading,
                icon,
                temperature,
                description,
                feelsLike,
                humidity,
                wind
            );

            weatherResult.appendChild(card);

        } catch (error) {
            weatherResult.textContent = error.message;

        } finally {
            weatherSearch.disabled = false;

            weatherSearch.textContent =
                "Get Weather Information";
        }
    });
}


// ==================================================
// 9. INITIALIZE APPLICATION
// ==================================================

updatePredictionCount();
renderPredictionHistory();

console.log("AgriVision AI frontend initialized successfully.");

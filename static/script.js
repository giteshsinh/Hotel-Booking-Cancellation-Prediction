/**
 * Hotel Booking Cancellation Prediction System
 * Client-Side Controller & Real-Time Inference Handler
 */

document.addEventListener("DOMContentLoaded", () => {
  setupLiveIndicators();
  setupFormAjaxSubmission();
  updateLiveCalculations();
});

/**
 * Attaches real-time listeners to dynamic input fields
 * to automatically update stay duration, party size, and past activity flags.
 */
function setupLiveIndicators() {
  const stayInputs = ["stays_in_weekend_nights", "stays_in_week_nights"];
  stayInputs.forEach(id => {
    const el = document.getElementById(id);
    if (el) el.addEventListener("input", updateLiveCalculations);
  });

  const guestInputs = ["adults", "children", "babies"];
  guestInputs.forEach(id => {
    const el = document.getElementById(id);
    if (el) el.addEventListener("input", updateLiveCalculations);
  });

  const historyInputs = ["previous_cancellations", "previous_bookings_not_canceled"];
  historyInputs.forEach(id => {
    const el = document.getElementById(id);
    if (el) el.addEventListener("input", updateLiveCalculations);
  });

  const arrivalDateInput = document.getElementById("arrival_date");
  if (arrivalDateInput) {
    arrivalDateInput.addEventListener("change", updateDateSummary);
    updateDateSummary();
  }
}

/**
 * Calculates live summaries for the top information pills
 */
function updateLiveCalculations() {
  // 1. Total Stay
  const weekend = parseInt(document.getElementById("stays_in_weekend_nights")?.value || "0", 10);
  const weekday = parseInt(document.getElementById("stays_in_week_nights")?.value || "0", 10);
  const totalStay = (isNaN(weekend) ? 0 : weekend) + (isNaN(weekday) ? 0 : weekday);
  const stayPill = document.getElementById("stat-total-stay");
  if (stayPill) {
    stayPill.innerHTML = `Total Stay: <strong>${totalStay} night${totalStay === 1 ? '' : 's'}</strong>`;
  }

  // 2. Total Guests
  const adults = parseInt(document.getElementById("adults")?.value || "0", 10);
  const children = parseInt(document.getElementById("children")?.value || "0", 10);
  const babies = parseInt(document.getElementById("babies")?.value || "0", 10);
  const totalGuests = (isNaN(adults) ? 0 : adults) + (isNaN(children) ? 0 : children) + (isNaN(babies) ? 0 : babies);
  const guestPill = document.getElementById("stat-total-guests");
  if (guestPill) {
    guestPill.innerHTML = `Total Guests: <strong>${totalGuests} guest${totalGuests === 1 ? '' : 's'}</strong>`;
  }

  // 3. Past Activity Flag
  const prevCancels = parseInt(document.getElementById("previous_cancellations")?.value || "0", 10);
  const prevNotCancels = parseInt(document.getElementById("previous_bookings_not_canceled")?.value || "0", 10);
  const hasHistory = (prevCancels + prevNotCancels) > 0;
  const historyPill = document.getElementById("stat-history-flag");
  if (historyPill) {
    historyPill.innerHTML = `Past Booking Activity: <strong>${hasHistory ? 'Yes (History)' : 'No (New Guest)'}</strong>`;
  }
}

/**
 * Updates arrival date hint with parsed breakdown
 */
function updateDateSummary() {
  const dateInput = document.getElementById("arrival_date");
  const hintEl = document.getElementById("date-breakdown-text");
  if (!dateInput || !hintEl) return;

  const val = dateInput.value;
  if (!val) {
    hintEl.textContent = "Select reservation arrival date.";
    return;
  }

  try {
    const d = new Date(val + "T00:00:00");
    if (!isNaN(d.getTime())) {
      const monthNames = [
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December"
      ];
      const month = monthNames[d.getMonth()];
      hintEl.textContent = `Arrival target: ${month} ${d.getDate()}, ${d.getFullYear()}`;
    }
  } catch (e) {
    hintEl.textContent = "Used to derive arrival year, month, day and week.";
  }
}

/**
 * Connects the form submit event to asynchronous fetch API
 * with smooth fallback and client-side validation.
 */
function setupFormAjaxSubmission() {
  const form = document.getElementById("prediction-form");
  if (!form) return;

  form.addEventListener("submit", async (e) => {
    e.preventDefault();

    // Client-side validation checks
    const adults = parseInt(document.getElementById("adults")?.value || "0", 10);
    const children = parseInt(document.getElementById("children")?.value || "0", 10);
    const babies = parseInt(document.getElementById("babies")?.value || "0", 10);
    if ((adults + children + babies) < 1) {
      showError("Invalid reservation: Total guest count (Adults + Children + Babies) must be at least 1.");
      return;
    }

    const leadTime = parseInt(document.getElementById("lead_time")?.value || "0", 10);
    if (leadTime < 0) {
      showError("Lead time cannot be negative.");
      return;
    }

    const adr = parseFloat(document.getElementById("adr")?.value || "0");
    if (adr < 0) {
      showError("Average Daily Rate (ADR) cannot be negative.");
      return;
    }

    dismissError();
    setLoadingState(true);

    try {
      const formData = new FormData(form);
      const response = await fetch("/api/predict", {
        method: "POST",
        body: formData,
        headers: {
          "Accept": "application/json"
        }
      });

      const data = await response.json();

      if (!response.ok || !data.success) {
        throw new Error(data.error || "Prediction request could not be processed.");
      }

      // Render prediction results dynamically
      renderPredictionResult(data);

      // On small screens, scroll smoothly to result panel
      if (window.innerWidth <= 960) {
        document.getElementById("result-panel")?.scrollIntoView({ behavior: "smooth" });
      }

    } catch (err) {
      console.warn("AJAX prediction failed, falling back to standard submission:", err);
      showError(err.message || "An error occurred while running the prediction model.");
    } finally {
      setLoadingState(false);
    }
  });
}

/**
 * Renders the returned XGBoost prediction into the DOM
 */
function renderPredictionResult(res) {
  // 1. Hide empty placeholder & show result view
  const emptyState = document.getElementById("empty-state");
  const resultState = document.getElementById("result-state");
  if (emptyState) emptyState.classList.add("hidden");
  if (resultState) resultState.classList.remove("hidden");

  // 2. Update status badge
  const statusBadge = document.getElementById("inference-status-badge");
  if (statusBadge) {
    statusBadge.textContent = "Evaluated";
  }

  // 3. Update Verdict Hero Box
  const verdictBox = document.getElementById("verdict-box");
  if (verdictBox) {
    verdictBox.className = `verdict-banner verdict-${res.risk_status}`;
  }

  const verdictLabel = document.getElementById("verdict-label");
  if (verdictLabel) {
    verdictLabel.textContent = res.prediction_label; // "Cancelled" or "Not Cancelled"
  }

  const verdictDesc = document.getElementById("verdict-desc");
  if (verdictDesc) {
    if (res.prediction === 1) {
      verdictDesc.textContent = "High probability that this reservation will be cancelled prior to check-in.";
    } else {
      verdictDesc.textContent = "This reservation is predicted to be fulfilled and checked in normally.";
    }
  }

  // 4. Update Probability Bars & Percentages
  const probCancelText = document.getElementById("prob-cancel-text");
  if (probCancelText) probCancelText.textContent = res.cancellation_percentage;

  const probCancelChipText = document.getElementById("prob-cancel-chip-text");
  if (probCancelChipText) probCancelChipText.textContent = res.cancellation_percentage;

  const probFulfillText = document.getElementById("prob-fulfill-text");
  if (probFulfillText) probFulfillText.textContent = res.fulfillment_percentage;

  const probFill = document.getElementById("probability-bar-fill");
  if (probFill) {
    probFill.className = `progress-fill progress-fill-${res.risk_status}`;
    probFill.style.width = `${(res.cancellation_probability * 100).toFixed(1)}%`;
  }

  // 5. Render Explainability Factors
  const riskList = document.getElementById("risk-factors-container");
  if (riskList) {
    if (res.risk_factors && res.risk_factors.length > 0) {
      riskList.innerHTML = `
        <div class="factors-subheading text-red">⚠️ Cancellation Risk Indicators:</div>
        <ul class="factors-list">
          ${res.risk_factors.map(f => `<li>${escapeHtml(f)}</li>`).join("")}
        </ul>
      `;
    } else {
      riskList.innerHTML = "";
    }
  }

  const favorableList = document.getElementById("favorable-factors-container");
  if (favorableList) {
    if (res.favorable_factors && res.favorable_factors.length > 0) {
      favorableList.innerHTML = `
        <div class="factors-subheading text-green">✅ Retention & Commitment Indicators:</div>
        <ul class="factors-list">
          ${res.favorable_factors.map(f => `<li>${escapeHtml(f)}</li>`).join("")}
        </ul>
      `;
    } else {
      favorableList.innerHTML = "";
    }
  }
}

/**
 * Button spinner and loading text
 */
function setLoadingState(isLoading) {
  const submitBtn = document.getElementById("submit-btn");
  const spinner = document.getElementById("loading-spinner");
  const btnText = document.getElementById("submit-btn-text");

  if (!submitBtn) return;

  if (isLoading) {
    submitBtn.disabled = true;
    if (spinner) spinner.classList.remove("hidden");
    if (btnText) btnText.textContent = "Predicting...";
  } else {
    submitBtn.disabled = false;
    if (spinner) spinner.classList.add("hidden");
    if (btnText) btnText.textContent = "Predict Cancellation";
  }
}

/**
 * Error banner management
 */
function showError(msg) {
  const banner = document.getElementById("error-banner");
  const errorText = document.getElementById("error-text");
  if (banner && errorText) {
    errorText.textContent = msg;
    banner.classList.remove("hidden");
    banner.scrollIntoView({ behavior: "smooth", block: "center" });
  }
}

function dismissError() {
  const banner = document.getElementById("error-banner");
  if (banner) {
    banner.classList.add("hidden");
  }
}

/**
 * Pre-configured realistic test scenarios
 */
const PRESETS = {
  high_risk: {
    hotel: "City Hotel",
    arrival_date: "2024-08-15",
    lead_time: 300,
    stays_in_weekend_nights: 1,
    stays_in_week_nights: 2,
    adults: 2,
    children: 0,
    babies: 0,
    country: "PRT",
    meal: "BB",
    market_segment: "Online TA",
    distribution_channel: "TA/TO",
    customer_type: "Transient",
    agent: 9,
    reserved_room_type: "A",
    assigned_room_type: "A",
    deposit_type: "Non Refund",
    adr: 115.00,
    is_repeated_guest: "0",
    previous_cancellations: 3,
    previous_bookings_not_canceled: 0,
    booking_changes: 0,
    days_in_waiting_list: 0,
    required_car_parking_spaces: 0,
    total_of_special_requests: 0
  },
  low_risk: {
    hotel: "Resort Hotel",
    arrival_date: "2024-07-20",
    lead_time: 7,
    stays_in_weekend_nights: 1,
    stays_in_week_nights: 2,
    adults: 2,
    children: 0,
    babies: 0,
    country: "PRT",
    meal: "BB",
    market_segment: "Direct",
    distribution_channel: "Direct",
    customer_type: "Transient",
    agent: 0,
    reserved_room_type: "A",
    assigned_room_type: "A",
    deposit_type: "No Deposit",
    adr: 85.00,
    is_repeated_guest: "1",
    previous_cancellations: 0,
    previous_bookings_not_canceled: 4,
    booking_changes: 1,
    days_in_waiting_list: 0,
    required_car_parking_spaces: 1,
    total_of_special_requests: 2
  }
};

/**
 * Loads a preset scenario and auto-submits to preview prediction
 */
function applyPreset(presetKey) {
  const data = PRESETS[presetKey];
  if (!data) return;

  Object.keys(data).forEach(fieldName => {
    const el = document.getElementById(fieldName);
    if (el) {
      el.value = data[fieldName];
    }
  });

  updateLiveCalculations();
  updateDateSummary();
  dismissError();

  // Auto-trigger prediction to immediately show result
  const form = document.getElementById("prediction-form");
  if (form) {
    const submitBtn = document.getElementById("submit-btn");
    submitBtn?.click();
  }
}

/**
 * Resets the form to standard default baseline
 */
function resetFormToDefaults() {
  const defaults = {
    hotel: "City Hotel",
    arrival_date: "2024-08-15",
    lead_time: 45,
    stays_in_weekend_nights: 1,
    stays_in_week_nights: 2,
    adults: 2,
    children: 0,
    babies: 0,
    country: "PRT",
    meal: "BB",
    market_segment: "Online TA",
    distribution_channel: "TA/TO",
    customer_type: "Transient",
    agent: 9,
    reserved_room_type: "A",
    assigned_room_type: "A",
    deposit_type: "No Deposit",
    adr: 100.00,
    is_repeated_guest: "0",
    previous_cancellations: 0,
    previous_bookings_not_canceled: 0,
    booking_changes: 0,
    days_in_waiting_list: 0,
    required_car_parking_spaces: 0,
    total_of_special_requests: 1
  };

  Object.keys(defaults).forEach(key => {
    const el = document.getElementById(key);
    if (el) el.value = defaults[key];
  });

  updateLiveCalculations();
  updateDateSummary();
  dismissError();

  // Reset result views
  const emptyState = document.getElementById("empty-state");
  const resultState = document.getElementById("result-state");
  if (emptyState) emptyState.classList.remove("hidden");
  if (resultState) resultState.classList.add("hidden");

  const statusBadge = document.getElementById("inference-status-badge");
  if (statusBadge) {
    statusBadge.textContent = "Awaiting Input";
  }

  const btnText = document.getElementById("submit-btn-text");
  if (btnText) {
    btnText.textContent = "Predict Cancellation";
  }
}

function escapeHtml(str) {
  if (!str) return "";
  return str.replace(/[&<>"']/g, (m) => {
    switch (m) {
      case "&": return "&amp;";
      case "<": return "&lt;";
      case ">": return "&gt;";
      case '"': return "&quot;";
      case "'": return "&#039;";
      default: return m;
    }
  });
}

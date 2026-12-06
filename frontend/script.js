// ============================================================
// MoodSense — Multilingual Emotion Detection
// Auto Detect + Manual Language Selection
// ============================================================

const API_URL = 'http://127.0.0.1:8000/predict';

const textInput = document.getElementById('textInput');
const language = document.getElementById('language');
const analyzeBtn = document.getElementById('analyzeBtn');
const clearBtn = document.getElementById('clearBtn');
const charCount = document.getElementById('charCount');

const resultSection = document.getElementById('resultSection');
const emotion = document.getElementById('emotion');
const confidence = document.getElementById('confidence');
const confidenceFill = document.getElementById('confidenceFill');
const confidenceLabel = document.getElementById('confidenceLabel');
const resultLanguage = document.getElementById('resultLanguage');

const emotionIcon = document.getElementById('emotionIcon');
const emotionDescription = document.getElementById('emotionDescription');
const insightText = document.getElementById('insightText');
const textLength = document.getElementById('textLength');

// ============================================================
// Supported languages
// ============================================================

const supportedLanguages = ['Auto', 'English', 'Roman Urdu', 'Roman Sindhi'];

// ============================================================
// Emotion icons and descriptions
// ============================================================

const emotionIcons = {
  angry: '😠',
  fear: '😨',
  happy: '😊',
  neutral: '😐',
  sad: '😔',
};

const descriptions = {
  angry: 'The text contains language associated with anger, irritation, or frustration.',
  fear: 'The text contains language associated with fear, worry, anxiety, or apprehension.',
  happy: 'The text contains positive language associated with happiness, satisfaction, or joy.',
  neutral: 'The text appears mostly factual, routine, or emotionally unmarked.',
  sad: 'The text contains language associated with sadness, disappointment, or distress.',
};

// ============================================================
// Modal styling
// ============================================================

function addModalStyles() {
  if (document.getElementById('moodSenseModalStyles')) {
    return;
  }

  const style = document.createElement('style');

  style.id = 'moodSenseModalStyles';

  style.textContent = `
    .ms-modal-backdrop {
      position: fixed;
      inset: 0;
      z-index: 9999;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 20px;
      background: rgba(14, 35, 62, 0.48);
      backdrop-filter: blur(5px);
    }

    .ms-modal {
      box-sizing: border-box;
      width: min(100%, 470px);
      padding: 26px;
      background: #fff;
      border: 1px solid #dce8f7;
      border-radius: 20px;
      box-shadow: 0 24px 70px rgba(15, 42, 78, 0.25);
      color: #17324f;
      font-family: inherit;
      animation: ms-modal-in 0.18s ease-out;
    }

    .ms-modal-icon {
      display: grid;
      place-items: center;
      width: 48px;
      height: 48px;
      margin-bottom: 15px;
      border-radius: 15px;
      background: #eaf3ff;
      color: #1675e8;
      font-size: 25px;
    }

    .ms-modal h2 {
      margin: 0 0 10px;
      color: #17324f;
      font-size: 22px;
      line-height: 1.3;
    }

    .ms-modal p {
      margin: 0 0 22px;
      color: #60748e;
      font-size: 14px;
      line-height: 1.7;
      white-space: pre-line;
    }

    .ms-modal-actions {
      display: flex;
      justify-content: flex-end;
      flex-wrap: wrap;
      gap: 10px;
    }

    .ms-modal button {
      padding: 12px 17px;
      border: 0;
      border-radius: 10px;
      font: inherit;
      font-weight: 700;
      cursor: pointer;
    }

    .ms-modal .ms-primary {
      background: #1479ee;
      color: #fff;
    }

    .ms-modal .ms-secondary {
      background: #eef3f9;
      color: #27435f;
    }

    .ms-modal button:focus-visible {
      outline: 3px solid #8bbdff;
      outline-offset: 3px;
    }

    @keyframes ms-modal-in {
      from {
        opacity: 0;
        transform: translateY(8px);
      }

      to {
        opacity: 1;
        transform: translateY(0);
      }
    }

    @media (max-width: 480px) {
      .ms-modal {
        padding: 21px;
      }

      .ms-modal-actions {
        flex-direction: column-reverse;
      }

      .ms-modal button {
        width: 100%;
      }
    }
  `;

  document.head.appendChild(style);
}

// ============================================================
// Display modal
// ============================================================

function showModal(title, message, onConfirm = null, confirmText = 'Correct Language') {
  addModalStyles();

  document.getElementById('moodSenseModal')?.remove();

  const backdrop = document.createElement('div');

  backdrop.id = 'moodSenseModal';
  backdrop.className = 'ms-modal-backdrop';

  backdrop.innerHTML = `
    <section
      class="ms-modal"
      role="dialog"
      aria-modal="true"
      aria-labelledby="msModalTitle"
      aria-describedby="msModalMessage"
    >
      <div class="ms-modal-icon" aria-hidden="true">◎</div>

      <h2 id="msModalTitle"></h2>

      <p id="msModalMessage"></p>

      <div class="ms-modal-actions">
        <button class="ms-secondary" type="button" data-close>
          Close
        </button>

        <button class="ms-primary" type="button" data-confirm>
          Confirm
        </button>
      </div>
    </section>
  `;

  backdrop.querySelector('#msModalTitle').textContent = title;
  backdrop.querySelector('#msModalMessage').textContent = message;

  backdrop.querySelector('[data-confirm]').textContent = confirmText;

  document.body.appendChild(backdrop);

  const closeModal = () => backdrop.remove();

  backdrop.querySelector('[data-close]').addEventListener('click', closeModal);

  backdrop.querySelector('[data-confirm]').addEventListener('click', () => {
    closeModal();

    if (typeof onConfirm === 'function') {
      onConfirm();
    }
  });

  backdrop.addEventListener('click', (event) => {
    if (event.target === backdrop) {
      closeModal();
    }
  });

  backdrop.querySelector('[data-confirm]').focus();
}

// ============================================================
// Character and word count
// ============================================================

function count() {
  if (!charCount || !textInput) return;
  charCount.textContent = `${textInput.value.length} / 1000`;
}

function updateTextLength(text) {
  if (!textLength) return;

  const trimmedText = text.trim();
  const wordCount = trimmedText ? trimmedText.split(/\s+/).length : 0;

  textLength.textContent = `${text.length} characters / ${wordCount} words`;
}

// ============================================================
// Display the original sentence alongside the emotion result
// ============================================================

function displayAnalyzedSentence(text) {
  if (!resultSection) return;
  let card = document.getElementById('analyzedSentenceCard');
  if (!card) {
    card = document.createElement('div');
    card.id = 'analyzedSentenceCard';
    card.className = 'analyzed-sentence-card';
    const label = document.createElement('div');
    label.className = 'analyzed-sentence-label';
    label.textContent = '“  ANALYZED SENTENCE';
    const sentence = document.createElement('p');
    sentence.id = 'analyzedSentenceText';
    sentence.className = 'analyzed-sentence-text';
    card.append(label, sentence);
    const emotionMain = resultSection.querySelector('.emotion-main');
    if (emotionMain) resultSection.insertBefore(card, emotionMain);
    else resultSection.appendChild(card);
  }
  const sentenceText = document.getElementById('analyzedSentenceText');
  if (sentenceText) sentenceText.textContent = text;
}

(function addAnalyzedSentenceStyles() {
  if (document.getElementById('analyzedSentenceStyles')) return;
  const style = document.createElement('style');
  style.id = 'analyzedSentenceStyles';
  style.textContent = `
    .analyzed-sentence-card { box-sizing: border-box; width: 100%; margin: 28px 0 24px; padding: 20px 24px; border: 1px solid rgba(108,99,255,.18); border-left: 4px solid #7565ee; border-radius: 16px; background: linear-gradient(110deg, rgba(119,104,238,.08), rgba(255,255,255,.92)); }
    .analyzed-sentence-label { margin-bottom: 10px; color: #7062e8; font-size: 12px; font-weight: 800; letter-spacing: 1.2px; text-transform: uppercase; }
    .analyzed-sentence-text { margin: 0; color: #252941; font-size: 17px; font-weight: 500; line-height: 1.7; overflow-wrap: anywhere; white-space: pre-wrap; }
    @media (max-width: 600px) { .analyzed-sentence-card { margin: 20px 0; padding: 16px 18px; } .analyzed-sentence-text { font-size: 15px; } }
  `;
  document.head.appendChild(style);
})();

// ============================================================
// Result language display
// ============================================================

function updateLanguageDisplay(data, selectedLanguage) {
  const detectedLanguage =
    data.detected_language ||
    data.language ||
    (selectedLanguage !== 'Auto' ? selectedLanguage : null);

  const languageCard = resultLanguage?.closest('.metric');

  if (selectedLanguage === 'Auto') {
    resultLanguage.textContent = detectedLanguage || 'Unknown';

    if (languageCard) {
      const label = languageCard.querySelector('small');
      const helper = languageCard.querySelector('span');

      if (label) {
        label.textContent = 'DETECTED LANGUAGE';
      }

      if (helper) {
        helper.textContent = 'Automatically identified by MoodSense';
      }
    }
  } else {
    resultLanguage.textContent = selectedLanguage;

    if (languageCard) {
      const label = languageCard.querySelector('small');
      const helper = languageCard.querySelector('span');

      if (label) {
        label.textContent = 'SELECTED LANGUAGE';
      }

      if (helper) {
        helper.textContent = 'Language selected for this analysis';
      }
    }
  }
}

// ============================================================
// Reset previous result
// ============================================================

function resetResult() {
  if (resultSection) resultSection.classList.add('hidden');

  if (emotion) emotion.textContent = '—';
  if (confidence) confidence.textContent = '—';
  if (confidenceLabel) confidenceLabel.textContent = '—';
  if (confidenceFill) confidenceFill.style.width = '0%';
  if (resultLanguage) resultLanguage.textContent = '—';
  if (emotionIcon) emotionIcon.textContent = '😊';

  if (emotionDescription) {
    emotionDescription.textContent = 'MoodSense is ready to analyze your text.';
  }

  if (insightText) {
    insightText.textContent =
      'The analysis will identify the dominant emotional category expressed in your text.';
  }

  if (textLength) textLength.textContent = '—';

  // Restore the default result-language label.
  const languageCard = resultLanguage?.closest('.metric');

  if (languageCard) {
    const label = languageCard.querySelector('small');
    const helper = languageCard.querySelector('span');

    if (label) label.textContent = 'DETECTED / SELECTED LANGUAGE';

    if (helper) {
      helper.textContent = 'Language information for this analysis';
    }
  }
}

// ============================================================
// Extract backend error message
// ============================================================

function getErrorMessage(data, fallback) {
  if (typeof data?.message === 'string' && data.message.trim()) {
    return data.message;
  }

  if (typeof data?.detail === 'string' && data.detail.trim()) {
    return data.detail;
  }

  if (Array.isArray(data?.detail)) {
    return data.detail.map((item) => item.msg || 'Invalid request').join('\n');
  }

  return fallback;
}

// ============================================================
// Initial language setup
// ============================================================

if (language && !supportedLanguages.includes(language.value)) {
  language.value = 'Auto';
}

const languageLabel = document.querySelector('label[for="language"]');

if (languageLabel) {
  languageLabel.textContent = '◎  Select Language';
}

const languageCard = resultLanguage?.closest('.metric');

if (languageCard) {
  const label = languageCard.querySelector('small');
  const helper = languageCard.querySelector('span');

  if (label) {
    label.textContent = 'DETECTED / SELECTED LANGUAGE';
  }

  if (helper) {
    helper.textContent = 'Language information for this analysis';
  }
}

// ============================================================
// Input events
// ============================================================

if (textInput) {
  textInput.addEventListener('input', () => {
    count();
    resetResult();
  });
}

if (language) {
  language.addEventListener('change', resetResult);
}

// ============================================================
// Clear button
// ============================================================

clearBtn?.addEventListener('click', () => {
  textInput.value = '';

  // Auto Detect is the default mode.
  language.value = 'Auto';

  resetResult();
  count();

  textInput.focus();
});

// ============================================================
// Example sentence buttons
// ============================================================

document.querySelectorAll('.example').forEach((example) => {
  example.addEventListener('click', () => {
    textInput.value = example.dataset.text || '';

    // Examples automatically choose their corresponding language.
    language.value = example.dataset.language || 'Auto';

    resetResult();
    count();

    textInput.focus();
  });
});

// ============================================================
// Main emotion analysis
// ============================================================

analyzeBtn?.addEventListener('click', async () => {
  const text = textInput?.value.trim() || '';
  const selectedLanguage = language?.value || 'Auto';

  // ----------------------------------------------------------
  // Check empty input
  // ----------------------------------------------------------

  if (!text) {
    showModal(
      'Text Required',
      'Please enter a sentence before analyzing its emotion.',
      () => textInput.focus(),
      'Enter Text'
    );

    textInput.focus();
    return;
  }

  // ----------------------------------------------------------
  // Check language selection
  // ----------------------------------------------------------

  if (!supportedLanguages.includes(selectedLanguage)) {
    showModal(
      'Choose a Language',
      'Please select Auto Detect, English, Roman Urdu, or Roman Sindhi.',
      () => language.focus(),
      'Select Language'
    );

    language.focus();
    return;
  }

  // ----------------------------------------------------------
  // Reset old results
  // ----------------------------------------------------------

  resetResult();

  analyzeBtn.disabled = true;

  const buttonText = analyzeBtn.querySelector('.button-text');
  const originalButtonText = buttonText?.textContent || 'Analyze Emotion';

  if (buttonText) buttonText.textContent = 'Analyzing...';

  // ----------------------------------------------------------
  // Send request to FastAPI
  // ----------------------------------------------------------

  try {
    const response = await fetch(API_URL, {
      method: 'POST',

      headers: {
        'Content-Type': 'application/json',
      },

      body: JSON.stringify({
        text: text,
        language: selectedLanguage,
      }),
    });

    let data;

    try {
      data = await response.json();
    } catch {
      throw new Error(`The backend returned an unreadable response (HTTP ${response.status}).`);
    }

    // --------------------------------------------------------
    // HTTP error
    // --------------------------------------------------------

    if (!response.ok) {
      throw new Error(getErrorMessage(data, `The backend returned HTTP ${response.status}.`));
    }

    // --------------------------------------------------------
    // Language validation error
    // --------------------------------------------------------

    if (!data || data.success !== true) {
      const errorType = data.error_type || '';

      let title = 'Please Check Your Input';

      let message = getErrorMessage(data, 'Please enter a valid sentence in a supported language.');

      let confirmText = 'Change Language';

      if (errorType === 'language_validation') {
        title = selectedLanguage === 'Auto' ? 'Language Not Identified' : 'Language Mismatch';

        if (selectedLanguage === 'Auto') {
          message +=
            '\n\nYou can select English, Roman Urdu, or Roman Sindhi manually and try again.';
        }
      }

      showModal(
        title,
        message,
        () => {
          language.focus();
        },
        confirmText
      );

      return;
    }

    // --------------------------------------------------------
    // Emotion prediction
    // --------------------------------------------------------

    if (!data.emotion || !Number.isFinite(Number(data.confidence))) {
      throw new Error('The backend response is missing the emotion or confidence value.');
    }

    const predictedEmotion = String(data.emotion).toLowerCase();
    const modelConfidence = Math.max(0, Math.min(Number(data.confidence), 100));

    if (emotion) emotion.textContent = data.emotion;

    if (confidence) confidence.textContent = `${modelConfidence.toFixed(2)}%`;

    if (confidenceLabel) {
      confidenceLabel.textContent = `${modelConfidence.toFixed(2)}% model confidence`;
    }

    // --------------------------------------------------------
    // Language result
    // --------------------------------------------------------

    updateLanguageDisplay(data, selectedLanguage);

    // --------------------------------------------------------
    // Emotion details
    // --------------------------------------------------------

    if (emotionIcon) emotionIcon.textContent = emotionIcons[predictedEmotion] || '🧠';

    if (emotionDescription) {
      emotionDescription.textContent = descriptions[predictedEmotion] || descriptions.neutral;
    }

    if (insightText) {
      insightText.textContent = descriptions[predictedEmotion] || descriptions.neutral;
    }

    // --------------------------------------------------------
    // Confidence progress bar
    // --------------------------------------------------------

    if (confidenceFill) confidenceFill.style.width = `${modelConfidence}%`;

    // --------------------------------------------------------
    // Text statistics
    // --------------------------------------------------------

    updateTextLength(text);
    displayAnalyzedSentence(text);

    // --------------------------------------------------------
    // Display result
    // --------------------------------------------------------

    if (resultSection) {
      resultSection.classList.remove('hidden');
      resultSection.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }
  } catch (err) {
    console.error('MoodSense API Error:', err);

    showModal(
      'Unable to Analyze Text',
      err instanceof TypeError
        ? 'Unable to connect to the MoodSense backend. Please make sure FastAPI is running at http://127.0.0.1:8000.'
        : `MoodSense could not analyze this input.\n\n${err.message}`,
      null,
      'Close'
    );
  } finally {
    analyzeBtn.disabled = false;

    if (buttonText) buttonText.textContent = originalButtonText;
  }
});

// Analyze with Ctrl+Enter / Cmd+Enter while typing.
textInput?.addEventListener('keydown', (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === 'Enter') {
    event.preventDefault();
    analyzeBtn?.click();
  }
});

// ============================================================
// Initialize page
// ============================================================

count();
resetResult();

// ============================================================
// Mobile Navigation
// ============================================================

const mobileMenuToggle = document.getElementById('mobileMenuToggle');
const topNavigation = document.getElementById('topNavigation');

if (mobileMenuToggle && topNavigation) {
  mobileMenuToggle.addEventListener('click', () => {
    const isOpen = topNavigation.classList.toggle('open');

    mobileMenuToggle.setAttribute('aria-expanded', isOpen);
    mobileMenuToggle.innerHTML = isOpen
      ? '<i class="fa-solid fa-xmark"></i>'
      : '<i class="fa-solid fa-bars"></i>';
  });

  topNavigation.querySelectorAll('a').forEach((link) => {
    link.addEventListener('click', () => {
      topNavigation.classList.remove('open');
      mobileMenuToggle.setAttribute('aria-expanded', 'false');
      mobileMenuToggle.innerHTML = '<i class="fa-solid fa-bars"></i>';
    });
  });
}

// ============================================================
// MoodSense — Live Dashboard Greeting, Date & Clock
// ============================================================

(() => {
  const greetingText = document.getElementById('greetingText');
  const currentDate = document.getElementById('currentDate');
  const liveClock = document.getElementById('liveClock');

  // Keep the original page compatible if these elements are absent.
  if (!greetingText && !currentDate && !liveClock) return;

  const dateFormatter = new Intl.DateTimeFormat(undefined, {
    weekday: 'long',
    month: 'long',
    day: 'numeric',
    year: 'numeric',
  });

  const clockFormatter = new Intl.DateTimeFormat(undefined, {
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  });

  function updateDashboardClock() {
    const now = new Date();
    const hour = now.getHours();

    if (greetingText) {
      let greeting = 'Good evening';

      if (hour >= 5 && hour < 12) {
        greeting = 'Good morning';
      } else if (hour >= 12 && hour < 17) {
        greeting = 'Good afternoon';
      }

      greetingText.textContent = `${greeting} — Welcome to MoodSense`;
    }

    if (currentDate) {
      currentDate.textContent = dateFormatter.format(now);
      currentDate.setAttribute('datetime', now.toISOString());
    }

    if (liveClock) {
      liveClock.textContent = clockFormatter.format(now);
      liveClock.setAttribute('datetime', now.toISOString());
    }
  }

  updateDashboardClock();

  // Refresh the displayed time every second.
  if (liveClock) {
    window.setInterval(updateDashboardClock, 1000);
  }
})();

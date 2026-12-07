// Configuration: same origin when served by FastAPI, otherwise match current host on port 8000
const API_BASE_URL = window.location.port === '8000'
    ? ''
    : `${window.location.protocol}//${window.location.hostname || '127.0.0.1'}:8000`;

// DOM Elements
const questionInput = document.getElementById('question-input');
const searchBtn = document.getElementById('search-btn');
const compactQuestionInput = document.getElementById('compact-question-input');
const compactSearchBtn = document.getElementById('compact-search-btn');

const loadingEl = document.getElementById('loading');
const errorEl = document.getElementById('error');
const errorMessageEl = document.getElementById('error-message');
const errorBackBtn = document.getElementById('error-back-btn');
const initialState = document.getElementById('initial-state');

const brandHomeLink = document.getElementById('brand-home-link');
const navHomeLink = document.getElementById('nav-home-link');
const getStartedBtn = document.getElementById('get-started-btn');
const ctaStartBtn = document.getElementById('cta-start-btn');
const loginBtn = document.getElementById('login-btn');

const solutionWorkspace = document.getElementById('solution-workspace');
const solutionCategory = document.getElementById('solution-category');
const solutionDifficulty = document.getElementById('solution-difficulty');
const solutionVerified = document.getElementById('solution-verified');
const solutionTitle = document.getElementById('solution-title');
const solutionAskedQuestion = document.getElementById('solution-asked-question');
const solutionSummary = document.getElementById('solution-summary');

const solutionHighlightsCard = document.getElementById('solution-highlights-card');
const solutionHighlightsList = document.getElementById('solution-highlights-list');
const solutionSections = document.getElementById('solution-sections');

const solutionCodeCard = document.getElementById('solution-code-card');
const solutionCodeTitle = document.getElementById('solution-code-title');
const solutionCodeLang = document.getElementById('solution-code-lang');
const solutionCodeSnippet = document.getElementById('solution-code-snippet');
const solutionCodeExplanation = document.getElementById('solution-code-explanation');
const copyCodeBtn = document.getElementById('copy-code-btn');

const solutionQaCard = document.getElementById('solution-qa-card');
const solutionQaList = document.getElementById('solution-qa-list');

const solutionMistakesCard = document.getElementById('solution-mistakes-card');
const solutionMistakesList = document.getElementById('solution-mistakes-list');

const solutionTipsCard = document.getElementById('solution-tips-card');
const solutionTipsList = document.getElementById('solution-tips-list');

const sourcesSection = document.getElementById('sources-section');
const sourcesList = document.getElementById('sources-list');

const copySolutionBtn = document.getElementById('copy-solution-btn');
const newSearchBtn = document.getElementById('new-search-btn');

let lastPlainAnswer = '';
let lastCodeSnippet = '';

// Search Triggers
searchBtn.addEventListener('click', () => handleSearch(questionInput.value));
questionInput.addEventListener('keypress', (e) => {
    if (e.key === 'Enter') handleSearch(questionInput.value);
});

compactSearchBtn.addEventListener('click', () => handleSearch(compactQuestionInput.value));
compactQuestionInput.addEventListener('keypress', (e) => {
    if (e.key === 'Enter') handleSearch(compactQuestionInput.value);
});

// Popular search chips + Feature cards
document.querySelectorAll('.chip, .feature-card').forEach(el => {
    el.addEventListener('click', () => {
        const query = el.dataset.query || el.textContent.trim();
        questionInput.value = query;
        handleSearch(query);
    });
});

// Navigation & CTA buttons
function resetToHome() {
    document.body.classList.remove('solution-mode');
    hideAll();
    initialState.classList.remove('hidden');
    window.scrollTo({ top: 0, behavior: 'smooth' });
    questionInput.focus();
}

function focusHeroSearch() {
    if (document.body.classList.contains('solution-mode')) {
        compactQuestionInput.focus();
        return;
    }
    window.scrollTo({ top: 0, behavior: 'smooth' });
    setTimeout(() => questionInput.focus(), 200);
}

newSearchBtn.addEventListener('click', resetToHome);
errorBackBtn.addEventListener('click', resetToHome);
brandHomeLink.addEventListener('click', (e) => {
    if (document.body.classList.contains('solution-mode')) {
        e.preventDefault();
        resetToHome();
    }
});
navHomeLink.addEventListener('click', (e) => {
    if (document.body.classList.contains('solution-mode')) {
        e.preventDefault();
        resetToHome();
    }
});

getStartedBtn.addEventListener('click', focusHeroSearch);
ctaStartBtn.addEventListener('click', focusHeroSearch);
loginBtn.addEventListener('click', () => {
    loginBtn.textContent = 'Guest Mode Active';
    setTimeout(() => {
        loginBtn.textContent = 'Login';
    }, 1800);
});

copySolutionBtn.addEventListener('click', () => copyTextWithFeedback(lastPlainAnswer, copySolutionBtn, 'Copy Solution'));
copyCodeBtn.addEventListener('click', () => copyTextWithFeedback(lastCodeSnippet, copyCodeBtn, 'Copy Code'));

async function copyTextWithFeedback(text, button, defaultLabel) {
    if (!text) return;
    try {
        await navigator.clipboard.writeText(text);
        button.textContent = 'Copied!';
        setTimeout(() => {
            button.textContent = defaultLabel;
        }, 1600);
    } catch {
        button.textContent = 'Copy failed';
        setTimeout(() => {
            button.textContent = defaultLabel;
        }, 1600);
    }
}

async function handleSearch(rawQuery) {
    const question = (rawQuery || '').trim();
    if (!question) return;

    questionInput.value = question;
    compactQuestionInput.value = question;

    document.body.classList.add('solution-mode');
    hideAll();
    showLoading();
    searchBtn.disabled = true;
    compactSearchBtn.disabled = true;
    window.scrollTo({ top: 0, behavior: 'smooth' });

    try {
        const response = await fetch(`${API_BASE_URL}/ask`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                question: question,
                top_k: 5
            })
        });

        const data = await response.json();
        if (!response.ok) {
            throw new Error(data.error || data.detail || `HTTP error! status: ${response.status}`);
        }

        lastPlainAnswer = data.answer || '';
        renderFullPageSolution(question, data.structured_answer, data.answer, data.sources || []);
        hideLoading();
    } catch (error) {
        console.error('Error:', error);
        hideLoading();
        showError(error.message || 'Failed to fetch solution. Please try again.');
    } finally {
        searchBtn.disabled = false;
        compactSearchBtn.disabled = false;
    }
}

function renderFullPageSolution(askedQuestion, structured, fallbackAnswer, sources) {
    const sol = structured || {
        title: askedQuestion,
        category: 'Placement Prep',
        difficulty: 'Medium',
        summary: fallbackAnswer || 'No summary available.',
        important_highlights: [],
        sections: [],
        practice_questions: [],
        common_mistakes: [],
        code_or_example: null,
        preparation_tips: [],
        verification: null
    };

    solutionTitle.textContent = sol.title || askedQuestion;
    solutionAskedQuestion.textContent = `Asked: "${askedQuestion}"`;
    solutionCategory.textContent = sol.category || 'Placement Prep';

    const diff = (sol.difficulty || 'Medium').trim();
    solutionDifficulty.textContent = diff;
    solutionDifficulty.className = `badge badge-difficulty ${diff.toLowerCase()}`;

    if (sol.verification && sol.verification.verified) {
        const passText = sol.verification.attempts > 1
            ? `✓ Verified (${sol.verification.attempts} passes)`
            : '✓ Verified';
        solutionVerified.textContent = passText;
        solutionVerified.title = sol.verification.note || '';
        solutionVerified.classList.remove('hidden');
    } else {
        solutionVerified.classList.add('hidden');
    }

    solutionSummary.textContent = sol.summary || fallbackAnswer || '';

    renderListCard(sol.important_highlights || [], solutionHighlightsCard, solutionHighlightsList);
    renderSections(sol.sections || []);
    renderCodeExample(sol.code_or_example);
    renderPracticeQA(sol.practice_questions || []);
    renderListCard(sol.common_mistakes || [], solutionMistakesCard, solutionMistakesList);
    renderListCard(sol.preparation_tips || [], solutionTipsCard, solutionTipsList);
    renderSources(sources);

    solutionWorkspace.classList.remove('hidden');
}

function renderListCard(items, cardEl, listEl) {
    if (!items || items.length === 0) {
        cardEl.classList.add('hidden');
        return;
    }

    listEl.innerHTML = items.map(item => `<li>${escapeHtml(item)}</li>`).join('');
    cardEl.classList.remove('hidden');
}

function renderSections(sections) {
    solutionSections.innerHTML = '';
    sections.forEach((sec, idx) => {
        const card = document.createElement('article');
        card.className = 'card';

        const pointsHtml = (sec.points || [])
            .map(pt => `<li>${escapeHtml(pt)}</li>`)
            .join('');

        card.innerHTML = `
            <div class="section-card-header">
                <span class="section-step-num">${idx + 1}</span>
                <h3 class="card-title">${escapeHtml(sec.heading || `Section ${idx + 1}`)}</h3>
            </div>
            <ul class="section-points">${pointsHtml}</ul>
        `;
        solutionSections.appendChild(card);
    });
}

function renderCodeExample(example) {
    if (!example || !example.snippet) {
        lastCodeSnippet = '';
        solutionCodeCard.classList.add('hidden');
        return;
    }

    lastCodeSnippet = example.snippet;
    solutionCodeTitle.textContent = example.title || 'Example';
    solutionCodeLang.textContent = example.language || 'text';
    solutionCodeSnippet.textContent = example.snippet;
    solutionCodeExplanation.textContent = example.explanation || '';
    solutionCodeCard.classList.remove('hidden');
}

function renderPracticeQA(items) {
    if (!items || items.length === 0) {
        solutionQaCard.classList.add('hidden');
        return;
    }

    solutionQaList.innerHTML = '';
    items.forEach((qa, idx) => {
        const item = document.createElement('div');
        item.className = 'qa-item';
        const answerText = qa.answer || qa.answer_hint || '';
        const keyPointHtml = qa.key_point
            ? `<div class="qa-keypoint">Key Point: ${escapeHtml(qa.key_point)}</div>`
            : '';

        item.innerHTML = `
            <div class="qa-question">Q${idx + 1}. ${escapeHtml(qa.question || '')}</div>
            <div class="qa-answer"><strong>Answer:</strong> ${escapeHtml(answerText)}</div>
            ${keyPointHtml}
        `;
        solutionQaList.appendChild(item);
    });
    solutionQaCard.classList.remove('hidden');
}

function renderSources(sources) {
    if (!sources || sources.length === 0) {
        sourcesSection.classList.add('hidden');
        return;
    }

    sourcesList.innerHTML = '';
    sources.forEach((source) => {
        const card = document.createElement('div');
        card.className = 'source-card';
        const metaHtml = createMetaTags(source.metadata || {});
        const content = source.text || 'No content available';

        card.innerHTML = `
            ${metaHtml}
            <div class="source-content">${escapeHtml(content)}</div>
        `;
        sourcesList.appendChild(card);
    });
    sourcesSection.classList.remove('hidden');
}

function createMetaTags(metadata) {
    const tags = [];
    if (metadata.category) tags.push(metadata.category);
    if (metadata.company) tags.push(metadata.company);
    if (metadata.topic) tags.push(metadata.topic);
    if (metadata.difficulty) tags.push(metadata.difficulty);

    if (tags.length === 0) return '';
    const tagsHtml = tags.map(tag => `<span class="source-tag">${escapeHtml(tag)}</span>`).join('');
    return `<div class="source-meta">${tagsHtml}</div>`;
}

function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = String(text ?? '');
    return div.innerHTML;
}

function showLoading() {
    loadingEl.classList.remove('hidden');
}

function hideLoading() {
    loadingEl.classList.add('hidden');
}

function showError(message) {
    errorMessageEl.textContent = message;
    errorEl.classList.remove('hidden');
}

function hideAll() {
    solutionWorkspace.classList.add('hidden');
    errorEl.classList.add('hidden');
    loadingEl.classList.add('hidden');
    initialState.classList.add('hidden');
}

questionInput.focus();

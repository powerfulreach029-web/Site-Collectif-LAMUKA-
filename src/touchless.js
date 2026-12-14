import { FilesetResolver, HandLandmarker } from '@mediapipe/tasks-vision';

const MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';
const WASM_BASE = '/mediapipe/wasm';

const camBtn = document.getElementById('touchless-btn');
const voiceBtn = document.getElementById('voice-btn');
const statusEl = document.getElementById('touchless-status');
const statusText = document.getElementById('touchless-text');
const statusIcon = document.getElementById('touchless-icon');
const camMenuBtn = document.getElementById('touchless-menu-btn');
const voiceMenuBtn = document.getElementById('voice-menu-btn');

// Camera state
let handLandmarker = null;
let modelPromise = null;
let stream = null;
let videoEl = null;
let cameraActive = false;
let lastVideoTime = -1;
let lastTimestamp = 0;
let lastHandSeenAt = 0;
let cameraTargetVelocity = 0;
let cameraCurrentVelocity = 0;
let pendingCount = 0;
let pendingDir = 0;
let pendingFrames = 0;
let confirmedCount = 0;
let confirmedDir = 0;

// Voice state
const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
let recognition = null;
let voiceActive = false;
let voiceTargetVelocity = 0;
let voiceCurrentVelocity = 0;
let voiceSpeedMultiplier = 1;
let lastVoiceResultIdx = -1;
let lastVoiceWordIdx = -1;
let lastVoiceCmd = null;
let voiceRestartTimer = 0;
let wasLiftReady = false;

// Shared animation loop state
let rafId = 0;
let lastLoopAt = 0;
let statusHideTimer = 0;

function setStatus(icon, text, isError = false) {
  if (!statusEl || !statusText || !statusIcon) return;
  clearTimeout(statusHideTimer);
  statusIcon.textContent = icon;
  statusText.textContent = text;
  statusEl.dataset.error = isError ? '1' : '0';
  statusEl.hidden = false;
  if (isError) {
    statusHideTimer = setTimeout(() => {
      if (!cameraActive && !voiceActive) statusEl.hidden = true;
    }, 5000);
  }
}

function hideStatusIfIdle() {
  if (!cameraActive && !voiceActive && statusEl) {
    statusEl.hidden = true;
  }
}

function updateButtons() {
  if (camBtn) {
    camBtn.setAttribute('aria-pressed', String(cameraActive));
    camBtn.setAttribute(
      'aria-label',
      cameraActive
        ? 'Désactiver la navigation sans contact (caméra)'
        : 'Activer la navigation sans contact (caméra)'
    );
    camBtn.classList.toggle('is-active', cameraActive);
  }
  if (camMenuBtn) {
    camMenuBtn.textContent = cameraActive
      ? 'Désactiver la navigation sans contact (caméra)'
      : 'Activer la navigation sans contact (caméra)';
  }
  if (voiceBtn) {
    voiceBtn.setAttribute('aria-pressed', String(voiceActive));
    voiceBtn.setAttribute(
      'aria-label',
      voiceActive ? 'Désactiver les commandes vocales' : 'Activer les commandes vocales'
    );
    voiceBtn.classList.toggle('is-active', voiceActive);
  }
  if (voiceMenuBtn) {
    voiceMenuBtn.textContent = voiceActive
      ? 'Désactiver les commandes vocales (micro)'
      : 'Activer les commandes vocales (micro)';
  }
}

function isMenuOpen() {
  const panel = document.getElementById('panel');
  return Boolean(panel && !panel.hidden);
}

function isFicheOpen() {
  const fiche = document.getElementById('fiche');
  return Boolean(fiche && !fiche.hidden && !isMenuOpen());
}

function isVisitOpen() {
  const visit = document.getElementById('visit');
  return Boolean(visit && !visit.hidden && !isMenuOpen() && !isFicheOpen());
}

function isLiftReady() {
  const lift = document.getElementById('lift');
  const visit = document.getElementById('visit');
  return Boolean(
    lift &&
      !lift.hidden &&
      !isMenuOpen() &&
      !isFicheOpen() &&
      (!visit || visit.hidden)
  );
}

function getActiveScrollContainer() {
  const panel = document.getElementById('panel');
  const fiche = document.getElementById('fiche');
  const visit = document.getElementById('visit');

  if (panel && !panel.hidden) return panel;
  if (fiche && !fiche.hidden) return fiche;
  if (visit && !visit.hidden) return visit;
  return window;
}

function applyScroll(deltaPx) {
  if (!Number.isFinite(deltaPx) || Math.abs(deltaPx) < 0.05) return false;
  const target = getActiveScrollContainer();
  if (target === window) {
    const maxY = Math.max(0, document.documentElement.scrollHeight - window.innerHeight);
    const prevY = window.scrollY;
    window.scrollBy({ top: deltaPx, behavior: 'auto' });
    if (deltaPx > 0 && window.scrollY >= maxY - 1 && prevY >= maxY - 1) return false;
    if (deltaPx < 0 && window.scrollY <= 1 && prevY <= 1) return false;
    return true;
  } else {
    const maxTop = Math.max(0, target.scrollHeight - target.clientHeight);
    const prevTop = target.scrollTop;
    target.scrollBy({ top: deltaPx, behavior: 'auto' });
    if (deltaPx > 0 && target.scrollTop >= maxTop - 1 && prevTop >= maxTop - 1) return false;
    if (deltaPx < 0 && target.scrollTop <= 1 && prevTop <= 1) return false;
    return true;
  }
}

function getBaseSpeedPxPerSec() {
  return Math.max(200, Math.min(420, window.innerHeight * 0.34));
}

// --- Camera Gesture Recognition ---

async function ensureModel() {
  if (handLandmarker) return handLandmarker;
  if (modelPromise) return modelPromise;

  modelPromise = (async () => {
    const vision = await FilesetResolver.forVisionTasks(WASM_BASE);
    try {
      handLandmarker = await HandLandmarker.createFromOptions(vision, {
        baseOptions: { modelAssetPath: MODEL_URL, delegate: 'GPU' },
        runningMode: 'VIDEO',
        numHands: 1,
        minHandDetectionConfidence: 0.52,
        minHandPresenceConfidence: 0.52,
        minTrackingConfidence: 0.52,
      });
    } catch {
      handLandmarker = await HandLandmarker.createFromOptions(vision, {
        baseOptions: { modelAssetPath: MODEL_URL, delegate: 'CPU' },
        runningMode: 'VIDEO',
        numHands: 1,
        minHandDetectionConfidence: 0.52,
        minHandPresenceConfidence: 0.52,
        minTrackingConfidence: 0.52,
      });
    }
    return handLandmarker;
  })();

  try {
    return await modelPromise;
  } catch (err) {
    modelPromise = null;
    throw err;
  }
}

function getHiddenVideo() {
  if (videoEl) return videoEl;
  const v = document.createElement('video');
  v.setAttribute('playsinline', '');
  v.muted = true;
  v.autoplay = true;
  v.setAttribute('aria-hidden', 'true');
  v.style.cssText =
    'position:fixed;width:1px;height:1px;opacity:0;pointer-events:none;left:-9999px;top:-9999px';
  document.body.appendChild(v);
  videoEl = v;
  return v;
}

function isoDist(a, b, aspect) {
  const dx = (a.x - b.x) * aspect;
  const dy = a.y - b.y;
  return Math.hypot(dx, dy);
}

/**
 * Analyzes hand landmarks:
 * - count: 0 (fist -> stop), 1..3 (scroll speed), 4 (open hand -> ready/pause)
 * - dir: pointing UP -> +1 (scroll DOWN), pointing DOWN -> -1 (scroll UP), 0 (sideways)
 */
function analyzeHandPose(landmarks, aspect) {
  if (!landmarks || landmarks.length < 21) return null;

  const wrist = landmarks[0];
  const midMcp = landmarks[9];
  const palmSize = isoDist(wrist, midMcp, aspect);
  if (palmSize < 0.032) return null;

  const fingerConfigs = [
    [5, 6, 8],
    [9, 10, 12],
    [13, 14, 16],
    [17, 18, 20],
  ];

  const extended = [];
  for (const [mcpIdx, pipIdx, tipIdx] of fingerConfigs) {
    const tipWrist = isoDist(wrist, landmarks[tipIdx], aspect);
    const pipWrist = isoDist(wrist, landmarks[pipIdx], aspect);
    const mcpWrist = isoDist(wrist, landmarks[mcpIdx], aspect);
    const tipMcp = isoDist(landmarks[mcpIdx], landmarks[tipIdx], aspect);

    const isExtended =
      tipWrist > pipWrist * 1.07 &&
      tipWrist > mcpWrist * 1.2 &&
      tipMcp > palmSize * 0.45;

    if (isExtended) {
      extended.push({ mcpIdx, tipIdx });
    }
  }

  const count = extended.length;
  if (count === 0) return { count: 0, dir: 0 };
  if (count >= 4) return { count: 4, dir: 0 };

  let sumDx = 0;
  let sumDy = 0;
  for (const f of extended) {
    sumDx += (landmarks[f.tipIdx].x - landmarks[f.mcpIdx].x) * aspect;
    sumDy += landmarks[f.tipIdx].y - landmarks[f.mcpIdx].y;
  }
  const avgDx = sumDx / count;
  const avgDy = sumDy / count;
  const len = Math.hypot(avgDx, avgDy);

  let dir = 0;
  if (len > 0.01) {
    const verticalCos = avgDy / len;
    if (verticalCos < -0.45) {
      dir = 1; // Finger pointing UP -> scroll DOWN
    } else if (verticalCos > 0.45) {
      dir = -1; // Finger pointing DOWN -> scroll UP
    }
  }

  return { count, dir };
}

function stopCameraScrollingImmediately() {
  cameraTargetVelocity = 0;
  cameraCurrentVelocity = 0;
  confirmedCount = 0;
  confirmedDir = 0;
  pendingCount = 0;
  pendingDir = 0;
  pendingFrames = 0;
}

function updateGestureState(pose, now) {
  if (!pose) {
    if (lastHandSeenAt && now - lastHandSeenAt > 140) {
      stopCameraScrollingImmediately();
      if (!voiceActive || voiceTargetVelocity === 0) {
        setStatus('✋', 'Caméra active · 1 à 3 doigts ↑ (descendre) / ↓ (monter)');
      }
    }
    return;
  }

  lastHandSeenAt = now;

  if (pose.count === 0) {
    stopCameraScrollingImmediately();
    voiceTargetVelocity = 0;
    voiceCurrentVelocity = 0;
    setStatus('✊', 'Poing fermé · Arrêt immédiat');
    return;
  }

  if (pose.count >= 4) {
    cameraTargetVelocity = 0;
    cameraCurrentVelocity = 0;
    confirmedCount = 4;
    confirmedDir = 0;
    pendingFrames = 0;
    setStatus('🖐️', 'Main prête · Pointez 1, 2 ou 3 doigts ↑ ou ↓');
    return;
  }

  if (pose.count === pendingCount && pose.dir === pendingDir) {
    pendingFrames += 1;
  } else {
    pendingCount = pose.count;
    pendingDir = pose.dir;
    pendingFrames = 1;
  }

  if (pendingFrames >= 2) {
    confirmedCount = pendingCount;
    confirmedDir = pendingDir;
  } else if (confirmedCount === 0 || confirmedCount === 4) {
    return;
  }

  if (confirmedDir === 0) {
    cameraTargetVelocity = 0;
    cameraCurrentVelocity = 0;
    setStatus('☝️', 'Pointez vers le haut ↑ ou le bas ↓');
    return;
  }

  const speedMultiplier = Math.min(3, Math.max(1, confirmedCount));
  cameraTargetVelocity = confirmedDir * speedMultiplier * getBaseSpeedPxPerSec();

  const fingerArrow = confirmedDir > 0 ? '↑' : '↓';
  const dirWord = confirmedDir > 0 ? 'Descente' : 'Montée';
  const speedWord =
    speedMultiplier === 1 ? 'lente (×1)' : speedMultiplier === 2 ? 'rapide (×2)' : 'très rapide (×3)';
  const fingerWord = speedMultiplier === 1 ? 'doigt' : 'doigts';

  setStatus(fingerArrow, `${speedMultiplier} ${fingerWord} ${fingerArrow} · ${dirWord} ${speedWord}`);
}

async function startCamera() {
  if (cameraActive) return;

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    setStatus('!', 'Caméra non prise en charge par ce navigateur.', true);
    return;
  }

  cameraActive = true;
  updateButtons();
  setStatus('…', 'Activation de la caméra…');

  try {
    const [mediaStream] = await Promise.all([
      navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: 'user',
          width: { ideal: 640 },
          height: { ideal: 480 },
        },
        audio: false,
      }),
      ensureModel(),
    ]);

    if (!cameraActive) {
      mediaStream.getTracks().forEach((t) => t.stop());
      return;
    }

    stream = mediaStream;
    const v = getHiddenVideo();
    v.srcObject = stream;
    await v.play();

    lastVideoTime = -1;
    lastHandSeenAt = 0;
    stopCameraScrollingImmediately();

    setStatus('✋', 'Caméra active · 1 à 3 doigts ↑ (descendre) / ↓ (monter)');
    ensureLoopRunning();
  } catch (err) {
    stopCamera(true);
    const denied =
      err && (err.name === 'NotAllowedError' || err.name === 'PermissionDeniedError');
    setStatus(
      '!',
      denied
        ? 'Accès à la caméra refusé.'
        : 'Impossible de démarrer la caméra.',
      true
    );
  }
}

function stopCamera(keepError = false) {
  cameraActive = false;
  if (stream) {
    stream.getTracks().forEach((t) => t.stop());
    stream = null;
  }
  if (videoEl) {
    videoEl.srcObject = null;
  }
  stopCameraScrollingImmediately();
  lastHandSeenAt = 0;
  updateButtons();
  if (!keepError) hideStatusIfIdle();
  maybeStopLoop();
}

// --- Voice Command Recognition ---

function normalizeFrench(str) {
  return str
    .toLowerCase()
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .replace(/[^a-z0-9\s]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

function matchFloorToken(word, prevWord = '') {
  const bigram = prevWord ? `${prevWord} ${word}` : '';

  if (/^(8|huit|huite|huitieme|uite)$/.test(word)) return '8';
  if (/^(7|sept|cette|cet|set|septieme)$/.test(word)) return '7';
  if (/^(6|six|sis|cisse|sixieme)$/.test(word)) return '6';
  if (/^(5|cinq|sain|saint|sein|cinquieme)$/.test(word)) return '5';
  if (/^(4|quatre|quatrieme)$/.test(word)) return '4';
  if (/^(3|trois|troie|troyes|troisieme)$/.test(word)) return '3';
  if (/^(2|deux|deuxieme)$/.test(word)) return '2';
  if (/^(1|un|une|hein|premier|premiere)$/.test(word)) return '1';
  if (
    /^(f|eff|ef|effe|conference)$/.test(word) ||
    /^(lettre f|etage f|salle f)$/.test(bigram)
  ) {
    return 'F';
  }
  return null;
}

function matchPhraseCommand(norm, menuOpen, ficheOpen) {
  // Control activation/deactivation phrases (work both in menu and anywhere)
  if (
    /\b(desactiver|desactive|desactivez|couper|coupe|arreter|arrete|eteindre|eteins|fermer)\b.*\b(navigation sans contact|sans contact|camera)\b/.test(
      norm
    )
  ) {
    return 'cam:off';
  }
  if (
    /\b(activer|active|activez|demarrer|allumer|ouvrir)\b.*\b(navigation sans contact|sans contact|camera)\b/.test(
      norm
    )
  ) {
    return 'cam:on';
  }
  if (
    /\b(desactiver|desactive|desactivez|couper|coupe|arreter|arrete|eteindre|eteins|fermer)\b.*\b(micro|micros|commande vocale|commandes vocales|vocal|vocale|voix)\b/.test(
      norm
    )
  ) {
    return 'voice:off';
  }
  if (
    /\b(activer|active|activez|demarrer|allumer)\b.*\b(micro|micros|commande vocale|commandes vocales)\b/.test(
      norm
    )
  ) {
    return 'voice:on';
  }

  // Menu section selection when hamburger menu is open
  if (menuOpen) {
    if (/\b(accueil|acceuil|montagne|montagnes)\b/.test(norm)) return 'menu:0';
    if (/\b(nuage|nuages)\b/.test(norm)) return 'menu:1';
    if (/\b(ville|villes)\b/.test(norm)) return 'menu:2';
    if (/\b(siege|sieges|lamuka|lamouka|muka|mouka|lamuca)\b/.test(norm)) return 'menu:3';
    if (/\b(ascenseur|ascenseurs)\b/.test(norm)) return 'menu:4';
    if (/\b(etage|etages|acces direct|fiche|fiches)\b/.test(norm)) return 'menu:5';
    if (/\b(fermer|ferme|fermez|quitter|retour)\b/.test(norm)) return 'menu:6';
  }

  if (ficheOpen) {
    if (/\b(fermer|ferme|fermez|retour|quitter)\b/.test(norm)) return 'fiche:close';
    if (/\b(visiter|visite|salles|3d|entrer)\b/.test(norm)) return 'fiche:visit';
  }

  // Open menu from anywhere
  if (!menuOpen && /\b(menu|menus|sommaire)\b/.test(norm)) {
    return 'menu:open';
  }

  return null;
}

function matchVoiceCommandToken(word, prevWord = '', liftReady = false, ficheOpen = false, visitOpen = false) {
  const bigram = prevWord ? `${prevWord} ${word}` : '';

  if (liftReady || ficheOpen) {
    const floor = matchFloorToken(word, prevWord);
    if (floor) return `floor:${floor}`;
  }

  if (liftReady && /^(visiter|visite|ouvrir|entrer|entre)$/.test(word)) {
    return 'enter_rooms';
  }

  if (visitOpen && /^(retour|ascenseur|fermer|ferme|quitter|sortir)$/.test(word)) {
    return 'exit_visit';
  }

  // Stop / Pause
  if (
    /^(stop|stoppe|stopper|stoppez|stope|arrete|arreter|arretez|arret|pause|halte|bloque|bloquer)$/.test(
      word
    )
  ) {
    return 'stop';
  }

  // Descends / Recule (scroll UP / backward)
  if (
    /^(descend|descends|descendre|descendez|descente|descendu|decend|decends|decent|dessin|recule|reculer|reculez|recules|recul)$/.test(
      word
    ) ||
    /^(des sans|des sens|de cent|de sans|de sens|200)$/.test(bigram) ||
    (!liftReady && !ficheOpen && word === '200')
  ) {
    return 'retreat';
  }

  // Monte / Avance (scroll DOWN / forward)
  if (
    /^(monte|monter|montez|montes|montee|montees|avance|avancer|avancez|avances|avant)$/.test(
      word
    ) ||
    /^(en avant|a vance)$/.test(bigram)
  ) {
    return 'advance';
  }

  return null;
}

function extractCommandFromResult(result) {
  const menuOpen = isMenuOpen();
  const ficheOpen = isFicheOpen();
  const liftReady = isLiftReady();
  const visitOpen = isVisitOpen();

  // Check all STT alternatives so near-homophones & multi-word menu phrases match reliably
  for (let a = 0; a < result.length; a++) {
    const norm = normalizeFrench(result[a]?.transcript || '');
    if (!norm) continue;
    const words = norm.split(' ');
    const tailIdx = words.length - 1;

    // 1. Check multi-word / context phrase commands on the recent tail first
    const tailPhrase = words.slice(Math.max(0, words.length - 7)).join(' ');
    const phraseCmd = matchPhraseCommand(tailPhrase, menuOpen, ficheOpen);
    if (phraseCmd) {
      if (tailIdx < lastVoiceWordIdx) continue;
      if (tailIdx === lastVoiceWordIdx && phraseCmd === lastVoiceCmd) continue;
      return { cmd: phraseCmd, wordIdx: tailIdx, speedMod: null };
    }

    // 2. Check single-word / bigram commands from newest word backward
    let speedMod = null;
    for (let i = words.length - 1; i >= Math.max(0, words.length - 4); i--) {
      if (/^(vite|rapide|accelere)$/.test(words[i])) speedMod = 2;
      else if (/^(lentement|doucement|lent)$/.test(words[i])) speedMod = 0.65;
    }

    for (let i = words.length - 1; i >= 0; i--) {
      if (i < lastVoiceWordIdx) break;
      const cmd = matchVoiceCommandToken(
        words[i],
        i > 0 ? words[i - 1] : '',
        liftReady,
        ficheOpen,
        visitOpen
      );
      if (cmd) {
        if (i === lastVoiceWordIdx && cmd === lastVoiceCmd) break;
        return { cmd, wordIdx: i, speedMod };
      }
    }
  }
  return null;
}

function triggerLiftFloor(floorKey) {
  const keysEl = document.getElementById('keys');
  const openBtn = document.getElementById('open');
  if (!keysEl) return false;

  const targetBtn = [...keysEl.children].find(
    (b) => b.textContent.trim().toUpperCase() === floorKey
  );
  if (!targetBtn) return false;

  voiceTargetVelocity = 0;
  voiceCurrentVelocity = 0;

  if (!targetBtn.disabled) {
    targetBtn.click();
    setStatus(
      '🛗',
      `Ascenseur · Direction ${floorKey === 'F' ? 'salle F' : 'étage ' + floorKey}`
    );
    return true;
  }

  if (openBtn && !openBtn.hidden && !openBtn.disabled) {
    openBtn.click();
    setStatus(
      '🛗',
      `Visite de ${floorKey === 'F' ? 'la salle F' : 'l’étage ' + floorKey}`
    );
    return true;
  }

  return false;
}

function triggerFicheFloor(floorKey) {
  const nav = document.getElementById('nav');
  if (!nav) return false;
  const targetBtn = [...nav.children].find(
    (b) => b.textContent.trim().toUpperCase() === floorKey
  );
  if (!targetBtn) return false;
  targetBtn.click();
  setStatus('📄', floorKey === 'F' ? 'Fiche · Nous rejoindre' : `Fiche · Étage ${floorKey}`);
  return true;
}

function closeMenuIfOpen() {
  const panel = document.getElementById('panel');
  if (panel) panel.hidden = true;
}

function applyVoiceCommand(cmd, speedMod) {
  if (speedMod !== null) {
    voiceSpeedMultiplier = speedMod;
  }

  if (cmd === 'cam:on') {
    closeMenuIfOpen();
    if (!cameraActive) startCamera();
    else setStatus('✋', 'Caméra sans contact déjà active');
    return;
  }

  if (cmd === 'cam:off') {
    closeMenuIfOpen();
    if (cameraActive) {
      stopCamera();
      if (voiceActive) setStatus('🎙️', 'Caméra désactivée · ' + getVoiceIdleMessage());
    }
    return;
  }

  if (cmd === 'voice:on') {
    closeMenuIfOpen();
    setStatus('🎙️', getVoiceIdleMessage());
    return;
  }

  if (cmd === 'voice:off') {
    closeMenuIfOpen();
    stopVoice();
    return;
  }

  if (cmd === 'menu:open') {
    const panel = document.getElementById('panel');
    if (panel) {
      voiceTargetVelocity = 0;
      voiceCurrentVelocity = 0;
      panel.hidden = false;
      setStatus('☰', 'Menu ouvert · Dites le nom d’une section ou « fermer »');
    }
    return;
  }

  if (cmd.startsWith('menu:')) {
    const idx = Number(cmd.slice(5));
    const goList = document.getElementById('go-list');
    const item = goList && goList.children[idx];
    if (item) {
      voiceTargetVelocity = 0;
      voiceCurrentVelocity = 0;
      item.click();
      setStatus('☰', `Menu · ${item.textContent}`);
    }
    return;
  }

  if (cmd === 'fiche:close') {
    const closeBtn = document.getElementById('x');
    if (closeBtn) {
      closeBtn.click();
      setStatus('🎙️', getVoiceIdleMessage());
    }
    return;
  }

  if (cmd === 'fiche:visit') {
    const goBtn = document.getElementById('go');
    if (goBtn) {
      goBtn.click();
      setStatus('🏛️', 'Visite des salles en 3D');
    }
    return;
  }

  if (cmd.startsWith('floor:')) {
    const floorKey = cmd.slice(6);
    if (isFicheOpen()) {
      triggerFicheFloor(floorKey);
    } else {
      triggerLiftFloor(floorKey);
    }
    return;
  }

  if (cmd === 'enter_rooms') {
    const openBtn = document.getElementById('open');
    if (openBtn && !openBtn.hidden && !openBtn.disabled) {
      voiceTargetVelocity = 0;
      voiceCurrentVelocity = 0;
      openBtn.click();
      setStatus('🛗', 'Ouverture des salles en 3D');
    }
    return;
  }

  if (cmd === 'exit_visit') {
    const outBtn = document.querySelector('#visit .out');
    if (outBtn) {
      voiceTargetVelocity = 0;
      voiceCurrentVelocity = 0;
      outBtn.click();
      setStatus('🛗', 'Retour à l’ascenseur');
    }
    return;
  }

  if (cmd === 'stop') {
    voiceTargetVelocity = 0;
    voiceCurrentVelocity = 0;
    setStatus('🎙️', 'Vocal : arrêt immédiat');
  } else if (cmd === 'advance') {
    // Monte / Avance -> défilement vers le bas (avancer dans le site)
    voiceTargetVelocity = voiceSpeedMultiplier * getBaseSpeedPxPerSec();
    setStatus('↓', 'Vocal : « monte / avance »');
  } else if (cmd === 'retreat') {
    // Descends / Recule -> défilement vers le haut (reculer dans le site)
    voiceTargetVelocity = -voiceSpeedMultiplier * getBaseSpeedPxPerSec();
    setStatus('↑', 'Vocal : « descends / recule »');
  }
}

function getVoiceIdleMessage() {
  if (isMenuOpen()) {
    return 'Menu ouvert · Dites une section ou « fermer »';
  }
  if (isFicheOpen()) {
    return 'Étages · Dites 1 à 7, F, « visiter » ou « fermer »';
  }
  if (isLiftReady()) {
    return 'Ascenseur · Dites un chiffre (1 à 8) ou F';
  }
  if (isVisitOpen()) {
    return 'Salles 3D · « monte / avance », « descends / recule » ou « retour »';
  }
  return 'Micro actif · « monte / avance », « descends / recule », « menu », « stop »';
}

function startVoice() {
  if (voiceActive) return;

  if (!SpeechRec) {
    setStatus('!', 'Commande vocale non supportée sur ce navigateur.', true);
    return;
  }

  clearTimeout(voiceRestartTimer);
  voiceActive = true;
  voiceTargetVelocity = 0;
  voiceCurrentVelocity = 0;
  voiceSpeedMultiplier = 1;
  lastVoiceResultIdx = -1;
  lastVoiceWordIdx = -1;
  lastVoiceCmd = null;
  wasLiftReady = isLiftReady();
  updateButtons();
  setStatus(wasLiftReady ? '🛗' : '🎙️', getVoiceIdleMessage());

  const rec = new SpeechRec();
  rec.lang = 'fr-FR';
  rec.continuous = true;
  rec.interimResults = true;
  rec.maxAlternatives = 5;

  rec.onresult = (event) => {
    if (!voiceActive) return;
    const idx = event.results.length - 1;
    if (idx < 0) return;

    if (idx !== lastVoiceResultIdx) {
      lastVoiceResultIdx = idx;
      lastVoiceWordIdx = -1;
      lastVoiceCmd = null;
    }

    const result = event.results[idx];
    const match = extractCommandFromResult(result);
    if (match) {
      lastVoiceWordIdx = match.wordIdx;
      lastVoiceCmd = match.cmd;
      applyVoiceCommand(match.cmd, match.speedMod);
    }

    if (result.isFinal) {
      lastVoiceWordIdx = -1;
      lastVoiceCmd = null;
    }
  };

  rec.onerror = (event) => {
    if (!voiceActive) return;
    if (event.error === 'not-allowed' || event.error === 'service-not-allowed') {
      stopVoice(true);
      setStatus('!', 'Accès au micro refusé.', true);
    } else if (event.error === 'audio-capture') {
      stopVoice(true);
      setStatus('!', 'Aucun microphone détecté.', true);
    }
  };

  rec.onend = () => {
    if (!voiceActive) return;
    lastVoiceResultIdx = -1;
    lastVoiceWordIdx = -1;
    lastVoiceCmd = null;
    clearTimeout(voiceRestartTimer);
    voiceRestartTimer = setTimeout(() => {
      if (!voiceActive || recognition !== rec) return;
      try {
        rec.start();
      } catch {
        // Ignore restart race if stopped concurrently
      }
    }, 60);
  };

  recognition = rec;
  try {
    rec.start();
    ensureLoopRunning();
  } catch {
    stopVoice(true);
    setStatus('!', 'Impossible d’activer le microphone.', true);
  }
}

function stopVoice(keepError = false) {
  voiceActive = false;
  clearTimeout(voiceRestartTimer);
  voiceTargetVelocity = 0;
  voiceCurrentVelocity = 0;
  wasLiftReady = false;
  if (recognition) {
    const r = recognition;
    recognition = null;
    try {
      r.onend = null;
      r.stop();
    } catch {
      // Ignore stop errors
    }
  }
  updateButtons();
  if (!keepError) hideStatusIfIdle();
  maybeStopLoop();
}

// --- Shared Animation Loop ---

function ensureLoopRunning() {
  if (rafId) return;
  lastLoopAt = 0;
  rafId = requestAnimationFrame(loop);
}

function maybeStopLoop() {
  if (!cameraActive && !voiceActive && rafId) {
    cancelAnimationFrame(rafId);
    rafId = 0;
  }
}

function loop(now) {
  if (!cameraActive && !voiceActive) {
    rafId = 0;
    return;
  }

  const frameDt = lastLoopAt
    ? Math.min(0.05, Math.max(0.001, (now - lastLoopAt) / 1000))
    : 0.016;
  lastLoopAt = now;

  const liftReady = isLiftReady();
  if (voiceActive && liftReady !== wasLiftReady) {
    wasLiftReady = liftReady;
    if (liftReady) {
      setStatus('🛗', 'Ascenseur · Dites un chiffre (1 à 8) ou F');
    } else if (voiceTargetVelocity === 0) {
      setStatus('🎙️', getVoiceIdleMessage());
    }
  }

  if (
    cameraActive &&
    videoEl &&
    handLandmarker &&
    videoEl.readyState >= 2 &&
    videoEl.videoWidth > 0
  ) {
    const vTime = videoEl.currentTime;
    if (vTime !== lastVideoTime) {
      lastVideoTime = vTime;
      const ts = Math.max(lastTimestamp + 1, Math.round(now));
      lastTimestamp = ts;

      const aspect = videoEl.videoWidth / Math.max(1, videoEl.videoHeight);
      const res = handLandmarker.detectForVideo(videoEl, ts);
      const landmarks = res?.landmarks?.[0];
      const pose = analyzeHandPose(landmarks, aspect);
      updateGestureState(pose, now);
    }
  }

  if (cameraTargetVelocity === 0) {
    cameraCurrentVelocity = 0;
  } else {
    cameraCurrentVelocity +=
      (cameraTargetVelocity - cameraCurrentVelocity) * Math.min(1, frameDt * 14);
  }

  if (voiceTargetVelocity === 0) {
    voiceCurrentVelocity = 0;
  } else {
    voiceCurrentVelocity +=
      (voiceTargetVelocity - voiceCurrentVelocity) * Math.min(1, frameDt * 10);
  }

  const totalVelocity =
    cameraCurrentVelocity !== 0 ? cameraCurrentVelocity : voiceCurrentVelocity;

  if (totalVelocity !== 0) {
    const moved = applyScroll(totalVelocity * frameDt);
    if (!moved && cameraCurrentVelocity === 0 && voiceCurrentVelocity !== 0) {
      voiceTargetVelocity = 0;
      voiceCurrentVelocity = 0;
      if (isLiftReady()) {
        setStatus('🛗', 'Ascenseur · Dites un chiffre (1 à 8) ou F');
      } else {
        setStatus('🎙️', totalVelocity > 0 ? 'Bas de page atteint' : 'Haut de page atteint');
      }
    }
  }

  rafId = requestAnimationFrame(loop);
}

export function toggleTouchless() {
  if (cameraActive) {
    stopCamera();
  } else {
    startCamera();
  }
}

export function toggleVoice() {
  if (voiceActive) {
    stopVoice();
  } else {
    startVoice();
  }
}

if (camBtn) camBtn.addEventListener('click', toggleTouchless);
if (voiceBtn) voiceBtn.addEventListener('click', toggleVoice);

if (camMenuBtn) {
  camMenuBtn.addEventListener('click', () => {
    const panel = document.getElementById('panel');
    if (panel) panel.hidden = true;
    toggleTouchless();
  });
}

if (voiceMenuBtn) {
  voiceMenuBtn.addEventListener('click', () => {
    const panel = document.getElementById('panel');
    if (panel) panel.hidden = true;
    toggleVoice();
  });
}

// Stop voice auto-scroll on manual touch/wheel so user always stays in control
const stopVoiceOnManual = () => {
  if (voiceActive && voiceTargetVelocity !== 0) {
    voiceTargetVelocity = 0;
    voiceCurrentVelocity = 0;
    setStatus('🎙️', getVoiceIdleMessage());
  }
};
window.addEventListener('wheel', stopVoiceOnManual, { passive: true });
window.addEventListener('touchstart', stopVoiceOnManual, { passive: true });

window.addEventListener('pagehide', () => {
  stopCamera();
  stopVoice();
});
window.addEventListener('beforeunload', () => {
  stopCamera();
  stopVoice();
});

updateButtons();

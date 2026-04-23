// ─────────────────────────────────────────────────────────────
//  DetectAge  —  verify.js
//  Bridge module: webcam → face-api.js crop → ONNX ViT → result
//  Usage: DetectAge.verify().then(result => { ... })
//  result = { granted, bucketLabel, confidence, allProbs }
// ─────────────────────────────────────────────────────────────

const DetectAge = (() => {

  // ── Config ───────────────────────────────────────────────
  const ONNX_PATH     = null; // set dynamically from basePath
  const COLLECT_COUNT  = 5;
  const VIT_SIZE       = 224;
  const ADULT_THRESHOLD = 3; // bucket index 3+ = 18+
  const BUCKETS = [
    '0-9', '10-14', '15-17', '18-20', '21-25', '26-35', '36-50', '51+'
  ];

  let faceApiLoaded = false;
  let onnxSession   = null;
  let faceMesh      = null;
  let basePath      = './';

  // ── Load models ──────────────────────────────────────────
  async function loadModels(onStatus) {
    const modelsUrl = basePath + 'models';
    const onnxUrl   = basePath + 'models/age_model.onnx';

    if (!faceApiLoaded) {
      onStatus('loading face detector…');
      await faceapi.nets.tinyFaceDetector.loadFromUri(modelsUrl);
      onStatus('loading gender model…');
      await faceapi.nets.ageGenderNet.loadFromUri(modelsUrl);
      faceApiLoaded = true;
    }

    if (!faceMesh) {
      onStatus('loading face mesh…');
      faceMesh = new FaceMesh({
        locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/face_mesh/${file}`
      });
      faceMesh.setOptions({
        maxNumFaces: 1,
        refineLandmarks: true,   // gives more precise eye landmarks
        minDetectionConfidence: 0.5,
        minTrackingConfidence: 0.5
      });
      await faceMesh.initialize();
    }

    if (!onnxSession) {
      onStatus('loading age model…');
      onnxSession = await ort.InferenceSession.create(onnxUrl, {
        executionProviders: ['wasm']
      });
    }
  }

  // ── Liveness: Eye Aspect Ratio with MediaPipe landmarks ─
  // MediaPipe Face Mesh provides 468 landmarks. Eye indices:
  // Left eye:  [33, 160, 158, 133, 153, 144]   (outer→top→top→inner→bottom→bottom)
  // Right eye: [362, 385, 387, 263, 373, 380]
  const LEFT_EYE_IDX  = [33, 160, 158, 133, 153, 144];
  const RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380];

  function eyeAspectRatio(landmarks, indices) {
    const p = indices.map(i => landmarks[i]);
    const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
    const A = dist(p[1], p[5]);
    const B = dist(p[2], p[4]);
    const C = dist(p[0], p[3]);
    return (A + B) / (2.0 * C);
  }

  const EAR_THRESHOLD       = 0.20;  // MediaPipe gives slightly different values
  const BLINKS_REQUIRED     = 2;
  const LIVENESS_TIMEOUT_MS = 15000; // 15 seconds

  // ── Preprocess face for ViT ──────────────────────────────
  function preprocessFace(video, box) {
    const crop = document.createElement('canvas');
    crop.width  = VIT_SIZE;
    crop.height = VIT_SIZE;
    const ctx = crop.getContext('2d');

    const pad = Math.round(box.width * 0.2);
    const sx = Math.max(0, box.x - pad);
    const sy = Math.max(0, box.y - pad);
    const sw = Math.min(video.videoWidth  - sx, box.width  + pad * 2);
    const sh = Math.min(video.videoHeight - sy, box.height + pad * 2);

    ctx.drawImage(video, sx, sy, sw, sh, 0, 0, VIT_SIZE, VIT_SIZE);

    const imageData = ctx.getImageData(0, 0, VIT_SIZE, VIT_SIZE).data;
    const float32   = new Float32Array(3 * VIT_SIZE * VIT_SIZE);

    const mean = [0.485, 0.456, 0.406];
    const std  = [0.229, 0.224, 0.225];

    for (let y = 0; y < VIT_SIZE; y++) {
      for (let x = 0; x < VIT_SIZE; x++) {
        const srcIdx = (y * VIT_SIZE + x) * 4;
        for (let c = 0; c < 3; c++) {
          const pixel = imageData[srcIdx + c] / 255.0;
          const dstIdx = c * VIT_SIZE * VIT_SIZE + y * VIT_SIZE + x;
          float32[dstIdx] = (pixel - mean[c]) / std[c];
        }
      }
    }

    return new ort.Tensor('float32', float32, [1, 3, VIT_SIZE, VIT_SIZE]);
  }

  // ── ONNX inference ───────────────────────────────────────
  async function classify(tensor) {
    const results = await onnxSession.run({ pixel_values: tensor });
    const logits  = Array.from(results.logits.data);

    const maxLogit = Math.max(...logits);
    const exps     = logits.map(l => Math.exp(l - maxLogit));
    const sumExps  = exps.reduce((a, b) => a + b, 0);
    const probs    = exps.map(e => e / sumExps);

    let bestIdx = 0;
    for (let i = 1; i < probs.length; i++) {
      if (probs[i] > probs[bestIdx]) bestIdx = i;
    }

    return {
      bucketIndex: bestIdx,
      bucketLabel: BUCKETS[bestIdx],
      confidence:  probs[bestIdx],
      allProbs:    BUCKETS.map((b, i) => ({ bucket: b, prob: probs[i] }))
    };
  }

  // ── Brightness detection ────────────────────────────────
  const BRIGHTNESS_THRESHOLD = 60; // 0-255, below this = too dark

  function measureBrightness(video) {
    const sample = document.createElement('canvas');
    sample.width = 64;  // downsample for speed
    sample.height = 48;
    const ctx = sample.getContext('2d');
    ctx.drawImage(video, 0, 0, 64, 48);
    const data = ctx.getImageData(0, 0, 64, 48).data;

    let sum = 0;
    const pixelCount = 64 * 48;
    for (let i = 0; i < data.length; i += 4) {
      // Perceived luminance: 0.299R + 0.587G + 0.114B
      sum += data[i] * 0.299 + data[i+1] * 0.587 + data[i+2] * 0.114;
    }
    return sum / pixelCount;
  }

  function activateScreenFlash(overlay) {
    overlay.style.background = 'rgba(255, 255, 255, 0.85)';
    overlay.style.backdropFilter = 'none';
  }

  function deactivateScreenFlash(overlay) {
    overlay.style.background = 'rgba(0, 0, 0, 0.75)';
    overlay.style.backdropFilter = 'blur(8px)';
  }

  // ── Build overlay DOM ────────────────────────────────────
  function buildOverlay() {
    const el = document.createElement('div');
    el.id = 'da-overlay';
    el.innerHTML = `
      <div id="da-modal">
        <div id="da-head">
          <div id="da-brand">
            <svg id="da-shield" width="20" height="20" viewBox="0 0 24 24" fill="none"
              stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">
              <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
            </svg>
            <div>
              <div id="da-name">detectage</div>
              <div id="da-sub">on-device age verification</div>
            </div>
          </div>
          <button id="da-close" aria-label="Close">&times;</button>
        </div>

        <div id="da-viewport">
          <video id="da-video" playsinline muted></video>
          <canvas id="da-canvas"></canvas>
          <div id="da-placeholder">camera off</div>
          <div id="da-scanline"></div>
        </div>

        <div id="da-status-bar">
          <div id="da-dot"></div>
          <span id="da-status">initializing…</span>
        </div>

        <div id="da-progress-wrap">
          <div id="da-progress-bar"></div>
        </div>

        <div id="da-result" class="da-hidden">
          <div id="da-result-icon"></div>
          <div id="da-result-text"></div>
          <div id="da-result-detail"></div>
        </div>

        <div id="da-actions">
          <button id="da-start-btn" class="da-btn da-btn-primary">Start Verification</button>
        </div>

        <div id="da-footer">
          All processing happens on your device. No data is transmitted or stored.
        </div>
      </div>
    `;
    document.body.appendChild(el);
    return el;
  }

  // ── Main verify function ─────────────────────────────────
  function verify(options = {}) {
    basePath = options.basePath || './';
    if (!basePath.endsWith('/')) basePath += '/';

    return new Promise((resolve) => {

      const overlay = buildOverlay();

      // DOM refs
      const video      = document.getElementById('da-video');
      const canvas     = document.getElementById('da-canvas');
      const placeholder= document.getElementById('da-placeholder');
      const statusEl   = document.getElementById('da-status');
      const dotEl      = document.getElementById('da-dot');
      const progressBar= document.getElementById('da-progress-bar');
      const resultBox  = document.getElementById('da-result');
      const resultIcon = document.getElementById('da-result-icon');
      const resultText = document.getElementById('da-result-text');
      const resultDetail=document.getElementById('da-result-detail');
      const startBtn   = document.getElementById('da-start-btn');
      const closeBtn   = document.getElementById('da-close');
      const scanline   = document.getElementById('da-scanline');
      const actionsEl  = document.getElementById('da-actions');

      let stream     = null;
      let detecting  = false;
      let animFrame  = null;
      let collected  = [];

      function setStatus(msg, color) {
        statusEl.textContent = msg;
        if (color) dotEl.style.background = color;
      }

      function setProgress(pct) {
        progressBar.style.width = pct + '%';
      }

      // ── Liveness check function ────────────────────────
      async function runLivenessCheck() {
        return new Promise(async (resolveLiveness) => {
          let blinkCount  = 0;
          let eyesClosed  = false;
          let startTime   = Date.now();
          let livenessActive = true;
          let processing  = false;

          setStatus('blink twice to verify you are real', '#ffb84d');
          dotEl.style.background = '#ffb84d';

          // MediaPipe callback handler (called when faceMesh has results)
          faceMesh.onResults((results) => {
            if (!livenessActive) return;

            const ctx = canvas.getContext('2d');
            ctx.clearRect(0, 0, canvas.width, canvas.height);

            if (results.multiFaceLandmarks && results.multiFaceLandmarks.length > 0) {
              const landmarks = results.multiFaceLandmarks[0];

              const leftEAR  = eyeAspectRatio(landmarks, LEFT_EYE_IDX);
              const rightEAR = eyeAspectRatio(landmarks, RIGHT_EYE_IDX);
              const avgEAR   = (leftEAR + rightEAR) / 2.0;

              // Draw a small indicator around the eye area for visual feedback
              const w = canvas.width, h = canvas.height;
              const eyeColor = avgEAR < EAR_THRESHOLD ? '#ffb84d' : 'rgba(255,255,255,0.3)';
              ctx.strokeStyle = eyeColor;
              ctx.lineWidth = 1.5;
              [LEFT_EYE_IDX, RIGHT_EYE_IDX].forEach(eyeIdx => {
                ctx.beginPath();
                eyeIdx.forEach((idx, i) => {
                  const pt = landmarks[idx];
                  const x = pt.x * w;
                  const y = pt.y * h;
                  if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
                });
                ctx.closePath();
                ctx.stroke();
              });

              // Detect blink: closed → open transition
              if (avgEAR < EAR_THRESHOLD) {
                eyesClosed = true;
              } else if (eyesClosed && avgEAR >= EAR_THRESHOLD) {
                blinkCount++;
                eyesClosed = false;
                setStatus(`blink detected ${blinkCount}/${BLINKS_REQUIRED}`, '#ffb84d');
                setProgress((blinkCount / BLINKS_REQUIRED) * 100);
              }

              if (blinkCount >= BLINKS_REQUIRED) {
                livenessActive = false;
                setStatus('liveness verified ✓', '#00e5a0');
                dotEl.style.background = '#00e5a0';
                setProgress(100);
                setTimeout(() => resolveLiveness(true), 600);
                return;
              }
            } else {
              setStatus('show your face to begin', '#888');
            }

            processing = false;
          });

          // Pump frames into MediaPipe
          async function pump() {
            if (!livenessActive) return;

            // Timeout
            if (Date.now() - startTime > LIVENESS_TIMEOUT_MS) {
              livenessActive = false;
              resolveLiveness(false);
              return;
            }

            if (!processing) {
              processing = true;
              try {
                await faceMesh.send({ image: video });
              } catch (err) {
                console.error('MediaPipe error:', err);
                processing = false;
              }
            }

            requestAnimationFrame(pump);
          }

          pump();
        });
      }

      function cleanup() {
        detecting = false;
        if (animFrame) cancelAnimationFrame(animFrame);
        if (stream) stream.getTracks().forEach(t => t.stop());
        deactivateScreenFlash(overlay);
        overlay.remove();
      }

      // Close = denied (user cancelled)
      closeBtn.onclick = () => {
        cleanup();
        resolve({ granted: false, reason: 'cancelled' });
      };

      // Clicking overlay backdrop = close
      overlay.onclick = (e) => {
        if (e.target === overlay) {
          cleanup();
          resolve({ granted: false, reason: 'cancelled' });
        }
      };

      // Start button
      startBtn.onclick = async () => {
        startBtn.disabled = true;
        startBtn.textContent = 'Loading…';

        try {
          // Load models
          await loadModels((msg) => setStatus(msg, '#888'));

          // Start camera
          setStatus('starting camera…', '#888');
          stream = await navigator.mediaDevices.getUserMedia({
            video: { width: 640, height: 480, facingMode: 'user' }
          });
          video.srcObject = stream;
          await new Promise(r => { video.onloadedmetadata = () => { video.play(); r(); }; });

          canvas.width  = video.videoWidth;
          canvas.height = video.videoHeight;
          placeholder.style.display = 'none';
          scanline.classList.add('da-scanning');

          // Check ambient brightness
          const brightness = measureBrightness(video);
          let flashActive = false;
          if (brightness < BRIGHTNESS_THRESHOLD) {
            activateScreenFlash(overlay);
            flashActive = true;
            setStatus('low light — screen flash active', '#ffb84d');
            // Wait a moment for the flash to illuminate the face
            await new Promise(r => setTimeout(r, 500));
          }

          // Hide start button
          actionsEl.innerHTML = '';

          // ── PHASE 1: LIVENESS CHECK ──────────────────────
          const livenessOk = await runLivenessCheck();
          if (!livenessOk) {
            scanline.classList.remove('da-scanning');
            resultBox.classList.remove('da-hidden');
            dotEl.style.background = '#ff4d6a';
            setStatus('liveness check failed', '#ff4d6a');
            resultIcon.innerHTML = `<svg width="40" height="40" viewBox="0 0 24 24" fill="none" stroke="#ff4d6a" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="15" y1="9" x2="9" y2="15"/><line x1="9" y1="9" x2="15" y2="15"/></svg>`;
            resultText.textContent = 'Spoofing Detected';
            resultText.style.color = '#ff4d6a';
            resultDetail.textContent = 'Could not verify a live person';
            progressBar.style.background = '#ff4d6a';
            actionsEl.innerHTML = `<button id="da-reset-btn" class="da-btn da-btn-ghost">Reset</button>
                                   <button id="da-cancel-btn" class="da-btn da-btn-ghost">Cancel</button>`;
            document.getElementById('da-reset-btn').onclick = () => location.reload();
            document.getElementById('da-cancel-btn').onclick = () => {
              cleanup();
              resolve({ granted: false, reason: 'liveness_failed' });
            };
            return;
          }

          // ── PHASE 2: AGE DETECTION ───────────────────────
          setProgress(0);
          progressBar.style.background = '#ffb84d';
          detecting = true;
          collected = [];
          setStatus('scanning age…', '#888');
          detect();

        } catch (err) {
          console.error(err);
          setStatus('camera access denied', '#ff4d6a');
          startBtn.disabled = false;
          startBtn.textContent = 'Retry';
        }
      };

      // Detection loop
      async function detect() {
        if (!detecting) return;

        const result = await faceapi
          .detectSingleFace(video, new faceapi.TinyFaceDetectorOptions({ inputSize: 224, scoreThreshold: 0.4 }))
          .withAgeAndGender();

        const ctx = canvas.getContext('2d');
        ctx.clearRect(0, 0, canvas.width, canvas.height);

        if (result) {
          const { box } = result.detection;

          // Draw face box
          ctx.strokeStyle = 'rgba(255,255,255,0.25)';
          ctx.lineWidth = 1;
          ctx.strokeRect(box.x, box.y, box.width, box.height);

          // Run ONNX classification (your model = age decision)
          try {
            const tensor = preprocessFace(video, box);
            const pred   = await classify(tensor);
            // Attach gender from face-api
            pred.gender = result.gender;
            collected.push(pred);

            const pct = Math.round((collected.length / COLLECT_COUNT) * 100);
            setProgress(pct);

            const dots = '.'.repeat((collected.length % 3) + 1);
            setStatus(`stabilizing${dots}  ${collected.length}/${COLLECT_COUNT}`, '#ffb84d');
            dotEl.style.background = '#ffb84d';

          } catch (err) {
            console.error('Classification error:', err);
          }

          // Enough samples — compute final result
          if (collected.length >= COLLECT_COUNT) {
            detecting = false;
            scanline.classList.remove('da-scanning');

            // Vote: most common bucket
            const votes = {};
            collected.forEach(p => {
              votes[p.bucketIndex] = (votes[p.bucketIndex] || 0) + 1;
            });
            let bestBucket = 0, bestCount = 0;
            for (const [idx, count] of Object.entries(votes)) {
              if (count > bestCount) { bestBucket = parseInt(idx); bestCount = count; }
            }

            // Vote: most common gender
            const genderVotes = {};
            collected.forEach(p => {
              if (p.gender) genderVotes[p.gender] = (genderVotes[p.gender] || 0) + 1;
            });
            let bestGender = '';
            let bgCount = 0;
            for (const [g, count] of Object.entries(genderVotes)) {
              if (count > bgCount) { bestGender = g; bgCount = count; }
            }
            const genderLabel = bestGender ? bestGender.charAt(0).toUpperCase() + bestGender.slice(1) : '';

            // Average confidence for winning bucket
            const winnerPreds = collected.filter(p => p.bucketIndex === bestBucket);
            const avgConf = winnerPreds.reduce((s, p) => s + p.confidence, 0) / winnerPreds.length;

            const granted = bestBucket >= ADULT_THRESHOLD;
            const label   = BUCKETS[bestBucket];
            const conf    = Math.round(avgConf * 100);

            // Show result
            setProgress(100);
            resultBox.classList.remove('da-hidden');

            if (granted) {
              dotEl.style.background = '#00e5a0';
              setStatus(`verified: ${label}`, '#00e5a0');
              resultIcon.innerHTML = `<svg width="40" height="40" viewBox="0 0 24 24" fill="none" stroke="#00e5a0" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>`;
              resultText.textContent = '18+';
              resultText.style.color = '#00e5a0';
              resultDetail.textContent = genderLabel ? `Gender: ${genderLabel}` : '';
              progressBar.style.background = '#00e5a0';
            } else {
              dotEl.style.background = '#ff4d6a';
              setStatus(`denied: ${label}`, '#ff4d6a');
              resultIcon.innerHTML = `<svg width="40" height="40" viewBox="0 0 24 24" fill="none" stroke="#ff4d6a" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="15" y1="9" x2="9" y2="15"/><line x1="9" y1="9" x2="15" y2="15"/></svg>`;
              resultText.textContent = 'Less than 18';
              resultText.style.color = '#ff4d6a';
              resultDetail.textContent = genderLabel ? `Gender: ${genderLabel}` : '';
              progressBar.style.background = '#ff4d6a';
            }

            // Add action buttons — always show reset for testing
            actionsEl.innerHTML = granted
              ? `<button id="da-continue-btn" class="da-btn da-btn-primary">Continue</button>
                 <button id="da-reset-btn" class="da-btn da-btn-ghost">Reset</button>`
              : `<button id="da-reset-btn" class="da-btn da-btn-ghost">Reset</button>
                 <button id="da-cancel-btn" class="da-btn da-btn-ghost">Cancel</button>`;

            // Reset always clears and re-scans
            document.getElementById('da-reset-btn').onclick = () => {
              resultBox.classList.add('da-hidden');
              setProgress(0);
              progressBar.style.background = '#ffb84d';
              collected = [];
              detecting = true;
              scanline.classList.add('da-scanning');

              // Re-check brightness
              const br = measureBrightness(video);
              if (br < BRIGHTNESS_THRESHOLD) {
                activateScreenFlash(overlay);
                setStatus('low light — screen flash active', '#ffb84d');
              } else {
                deactivateScreenFlash(overlay);
                setStatus('scanning…', '#888');
              }

              detect();
            };

            if (granted) {
              document.getElementById('da-continue-btn').onclick = () => {
                cleanup();
                resolve({
                  granted: true,
                  bucketIndex: bestBucket,
                  bucketLabel: label,
                  confidence: avgConf,
                  allProbs: collected[collected.length - 1].allProbs
                });
              };
            } else {
              document.getElementById('da-cancel-btn').onclick = () => {
                cleanup();
                resolve({ granted: false, reason: 'denied', bucketLabel: label });
              };
            }

            return; // stop loop
          }

        } else {
          // No face — reset if we were collecting
          if (collected.length > 0) {
            collected = [];
            setProgress(0);
          }
          setStatus('no face detected', '#888');
        }

        animFrame = requestAnimationFrame(detect);
      }

    }); // end Promise
  }

  // ── Public API ───────────────────────────────────────────
  return { verify, BUCKETS };

})();
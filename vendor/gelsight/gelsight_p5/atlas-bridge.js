// Tactile Atlas desktop adapter. The original reconstruction and mesh renderer remain upstream.
let atlasBridge = null;
let atlasInput = null;
let atlasLoading = false;
let atlasNormalCanvas = document.createElement('canvas');
atlasNormalCanvas.width = 320;
atlasNormalCanvas.height = 240;
const atlasNormalContext = atlasNormalCanvas.getContext('2d');
const gridCapture = new URLSearchParams(location.search).get('gridCapture') === '1';
let gridCanvas = null;
let gridRevision = null;

function atlasBase64(array) {
  const bytes = new Uint8Array(array.buffer, array.byteOffset, array.byteLength);
  let encoded = '';
  for (let i = 0; i < bytes.length; i += 8192) encoded += String.fromCharCode(...bytes.subarray(i, i + 8192));
  return btoa(encoded);
}

function atlasResult(imageData, depth, gx, gy) {
  if (gridCanvas) gridCanvas.getContext('2d').putImageData(imageData, 0, 0);
  if (!gridCapture) {
    const rgba = new Uint8ClampedArray(320 * 240 * 4);
    for (let i = 0; i < gx.length; i++) {
      const magnitude = Math.hypot(gx[i], gy[i], 1);
      rgba[i*4] = (-gx[i]/magnitude + 1)*127.5;
      rgba[i*4+1] = (-gy[i]/magnitude + 1)*127.5;
      rgba[i*4+2] = (1/magnitude + 1)*127.5;
      rgba[i*4+3] = 255;
    }
    atlasNormalContext.putImageData(new ImageData(rgba, 320, 240), 0, 0);
  }
  if (atlasBridge && atlasInput) {
    atlasBridge.processed(JSON.stringify({
      sequence: atlasInput.sequence, stamp: atlasInput.stamp, simulatedForce: atlasInput.force,
      revision: gridRevision, range: state.depthDisplayRange,
      rgba: atlasBase64(imageData.data), depth: atlasBase64(depth),
      gx: atlasBase64(gx), gy: atlasBase64(gy),
      calibrated: !!state.baseline && !state.calibrating && !state.calibrationDirty,
      signature: JSON.stringify({crop: state.cropRect, lambda: poissonLambda(), alpha: inputSmoothingAlpha(),
        quality: state.liveInferenceMode, source: atlasInput.source})
    }));
  }
}

function atlasCalibrate() {
  state.baseline = null;
  state.baselineCount = 0;
  state.baselineAccum = new Float32Array(Core.PIXELS);
  state.calibrationDirty = false;
  state.calibrating = true;
  resetInputSmoothing();
  resetDepthDisplayRange();
}

// Native capture owns the camera, sequence numbers and monotonic timestamps.
maybeProcessLiveFrame = function () {};
const atlasOriginalSetup = setup;
setup = function () {
  atlasOriginalSetup();
  if (gridCapture) {
    gridCanvas = document.createElement('canvas');
    gridCanvas.id = 'grid-rgb';
    gridCanvas.width = 320;
    gridCanvas.height = 240;
    const style = document.createElement('style');
    style.textContent = 'body > :not(#grid-rgb){display:none!important}html,body{margin:0!important;padding:0!important;overflow:hidden!important;background:#121212}#grid-rgb{display:block;width:100vw;height:100vh;object-fit:contain}';
    document.head.appendChild(style);
    document.body.appendChild(gridCanvas);
  }
  pixelDensity(1);
  frameRate(15);
  // The grid window paints each camera packet directly to its RGB canvas.
  if (gridCapture) noLoop();
};
shouldUseLiveHalfInference = function () {
  return state.liveInferenceMode === 'half' && isWasmMlpMode();
};
drawPanels = function () {
  const margin = 18, top = 146, gap = 36;
  const w = Math.max(160, Math.min((width-80)/2, (height-270)/1.5));
  const h = w * .75;
  const x2 = margin + w + gap, y2 = top + h + 48;
  drawPanelLabel('01  CAMERA', margin, top-14);
  drawFrame(margin, top, w, h);
  drawPanelLabel('02  DEPTH · solver units', x2, top-14);
  drawDepth(x2, top, w, h);
  drawPanelLabel('03  SURFACE · drag to rotate', margin, y2-14);
  drawMesh(margin, y2, w, h);
  drawPanelLabel('04  NORMAL MAP · RGB = XYZ', x2, y2-14);
  drawPanelBack(x2, y2, w, h);
  drawingContext.drawImage(atlasNormalCanvas, x2, y2, w, h);
  positionZScaleControl(margin+w+2, y2+h);
  positionMeshInterpolationControl(margin+w+2, y2);
};

new QWebChannel(qt.webChannelTransport, function(channel) {
  atlasBridge = channel.objects.atlas;
  atlasBridge.frame.connect(async function(payload) {
    if (typeof state === 'undefined' || atlasLoading || state.busy || !state.cv || !state.session) {
      atlasBridge.idle();
      return;
    }
    atlasLoading = true;
    try {
      const packet = JSON.parse(payload);
      if (gridCapture) {
        if (packet.settings.revision !== gridRevision) {
          gridRevision = packet.settings.revision;
          ui.inputSmoothingAlpha.value(packet.settings.alpha);
          ui.poissonLambda.value(packet.settings.lambda);
          state.liveInferenceMode = packet.settings.quality;
          state.baseline = null;
          state.calibrating = false;
          resetInputSmoothing();
          resetDepthDisplayRange();
        }
        state.cropFraction = 0.10;
        state.cropRect = {x:0.10, y:0.10, w:0.80, h:0.80};
      }
      const img = new Image();
      img.src = 'data:image/png;base64,' + packet.image;
      await img.decode();
      atlasInput = packet;
      state.sampleImage = img;
      state.frameIndex++;
      // Disable temporal lag in feedback. Camera/model baseline remains upstream's 50-frame calibration.
      if (!gridCapture) ui.inputSmoothingAlpha.value(0);
      for (const elementName of ['deviceSelect','cameraResolutionSelect','enableButton','sampleDemo',
                          'calibrateButton','exportButton','alphaLabel','qualityLabel']) ui[elementName]?.hide();
      await processSourceFrame(img);
    } catch (e) { atlasBridge.error(String(e)); }
    finally { atlasLoading = false; atlasBridge.idle(); }
  });
  atlasBridge.ready();
});

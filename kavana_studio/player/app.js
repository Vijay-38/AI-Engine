import * as THREE from "three";

// Standard HumanML3D 22-joint edges (matches motion_schema.py & MoMask output)
const SKELETON_EDGES = [
  [0, 1], [0, 2], [0, 3], [1, 4], [2, 5], [3, 6],
  [4, 7], [5, 8], [6, 9], [7, 10], [8, 11], [9, 12],
  [9, 13], [9, 14], [12, 15], [13, 16], [14, 17],
  [16, 18], [17, 19], [18, 20], [19, 21],
];

const REST_OFFSETS = [
  [0.0, 0.94, 0.0],    // 0 pelvis
  [0.1, -0.04, 0.0],   // 1 left_hip
  [-0.1, -0.04, 0.0],  // 2 right_hip
  [0.0, 0.12, 0.0],    // 3 spine1
  [0.0, -0.42, 0.0],   // 4 left_knee
  [0.0, -0.42, 0.0],   // 5 right_knee
  [0.0, 0.15, 0.0],    // 6 spine2
  [0.0, -0.4, 0.0],    // 7 left_ankle
  [0.0, -0.4, 0.0],    // 8 right_ankle
  [0.0, 0.15, 0.0],    // 9 spine3
  [0.0, -0.08, 0.14],  // 10 left_foot
  [0.0, -0.08, 0.14],  // 11 right_foot
  [0.0, 0.14, 0.0],    // 12 neck
  [0.08, 0.08, 0.0],   // 13 left_collar
  [-0.08, 0.08, 0.0],  // 14 right_collar
  [0.0, 0.13, 0.0],    // 15 head
  [0.11, -0.01, 0.0],  // 16 left_shoulder
  [-0.11, -0.01, 0.0], // 17 right_shoulder
  [0.26, -0.02, 0.0],  // 18 left_elbow
  [-0.26, -0.02, 0.0], // 19 right_elbow
  [0.24, -0.02, 0.0],  // 20 left_wrist
  [-0.24, -0.02, 0.0], // 21 right_wrist
];

const PARENTS = [
  -1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19,
];

const CHARACTER_SPECS = {
  aanya: {
    name: "Aanya",
    skin: 0xf1bfa0,
    top: 0xec9cb0,
    pants: 0x7b98b8,
    hair: 0x3b241d,
    badgeColor: "#ffd3de",
    homeX: 0.0,
    homeZ: 0.35,
    scale: 0.94,
    rotY: 0.05,
    longHair: true,
  },
  rohan: {
    name: "Rohan",
    skin: 0xe6ad8a,
    top: 0x1e1d22,
    pants: 0x26344a,
    hair: 0x1a1518,
    badgeColor: "#c4b5fd",
    homeX: -0.95,
    homeZ: -0.35,
    scale: 1.02,
    rotY: 0.45,
    backpack: true,
  },
  ranbir: {
    name: "Ranbir",
    skin: 0xe9b493,
    top: 0xf1edf2,
    pants: 0x27262d,
    hair: 0x2a1d19,
    badgeColor: "#fde68a",
    homeX: 0.95,
    homeZ: -0.25,
    scale: 1.03,
    rotY: -0.45,
  },
};

const QUICK_CLIPS = [
  "idle_talk",
  "confront_angry",
  "cry_and_leave",
  "hand_notebook_shy",
  "turn_away_jealous",
  "hold_hands_happy",
  "grab_wrist_stop",
  "dramatic_stop",
  "shy_wave",
  "angry_point",
];

// Camera presets (9:16 portrait framing)
const CAMERA_PRESETS = {
  two_shot: { pos: new THREE.Vector3(0.0, 1.48, 3.65), look: new THREE.Vector3(0.0, 1.18, 0.0) },
  closeup_aanya: { pos: new THREE.Vector3(0.05, 1.48, 1.85), look: new THREE.Vector3(0.0, 1.38, 0.35) },
  closeup_rohan: { pos: new THREE.Vector3(-0.78, 1.56, 1.35), look: new THREE.Vector3(-0.95, 1.48, -0.35) },
  closeup_ranbir: { pos: new THREE.Vector3(0.78, 1.56, 1.45), look: new THREE.Vector3(0.95, 1.48, -0.25) },
};

// -------------------- 3D Scene Setup --------------------
const canvas = document.getElementById("scene-canvas");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.12;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x2a1f24);
scene.fog = new THREE.FogExp2(0x2d2124, 0.09);

const camera = new THREE.PerspectiveCamera(42, 9 / 16, 0.1, 40);
camera.position.copy(CAMERA_PRESETS.two_shot.pos);
const currentLookAt = CAMERA_PRESETS.two_shot.look.clone();
const targetCamPos = CAMERA_PRESETS.two_shot.pos.clone();
const targetLookAt = CAMERA_PRESETS.two_shot.look.clone();

// Warm golden-hour campus lighting
scene.add(new THREE.HemisphereLight(0xffe7cc, 0x3b2a3e, 1.15));
const keyLight = new THREE.DirectionalLight(0xffdcb0, 2.2);
keyLight.position.set(3.2, 4.8, 3.0);
keyLight.castShadow = true;
keyLight.shadow.mapSize.set(1024, 1024);
scene.add(keyLight);

const rimLight = new THREE.DirectionalLight(0x9fb8ff, 0.9);
rimLight.position.set(-2.5, 2.8, -3.2);
scene.add(rimLight);

function buildHallwayEnvironment() {
  const floorGeo = new THREE.PlaneGeometry(18, 18);
  const floorMat = new THREE.MeshStandardMaterial({ color: 0x5c463d, roughness: 0.72, metalness: 0.08 });
  const floor = new THREE.Mesh(floorGeo, floorMat);
  floor.rotation.x = -Math.PI / 2;
  floor.receiveShadow = true;
  scene.add(floor);

  const wallMat = new THREE.MeshStandardMaterial({ color: 0x8f7465, roughness: 0.9 });
  const backWall = new THREE.Mesh(new THREE.PlaneGeometry(14, 7), wallMat);
  backWall.position.set(0, 3.5, -3.6);
  scene.add(backWall);

  // Warm sunlit arch windows along the back hallway
  const winGlowMat = new THREE.MeshBasicMaterial({ color: 0xffe4b8 });
  for (let i = -2; i <= 2; i++) {
    const win = new THREE.Mesh(new THREE.PlaneGeometry(1.15, 2.4), winGlowMat);
    win.position.set(i * 2.1, 2.15, -3.55);
    scene.add(win);
    const frame = new THREE.Mesh(
      new THREE.BoxGeometry(1.26, 2.52, 0.08),
      new THREE.MeshStandardMaterial({ color: 0x4b352c, roughness: 0.7 })
    );
    frame.position.set(i * 2.1, 2.15, -3.57);
    scene.add(frame);
  }
}
buildHallwayEnvironment();

// -------------------- Articulated 22-Joint Character --------------------
function limbRadius(parentIdx, childIdx) {
  if (parentIdx === 0 && childIdx === 3) return 0.115;
  if (parentIdx === 3 && childIdx === 6) return 0.125;
  if (parentIdx === 6 && childIdx === 9) return 0.135;
  if (parentIdx === 9 && childIdx === 12) return 0.048;
  if ([1, 2, 4, 5].includes(parentIdx)) return 0.068;
  if ([16, 17, 18, 19].includes(parentIdx)) return 0.044;
  return 0.04;
}

class CharacterRig {
  constructor(id, spec) {
    this.id = id;
    this.spec = spec;
    this.group = new THREE.Group();
    this.group.position.set(spec.homeX, 0, spec.homeZ);
    this.group.rotation.y = spec.rotY;
    this.group.scale.setScalar(spec.scale);
    scene.add(this.group);

    this.emotion = "neutral";
    this.speaking = false;
    this.motionClipId = "idle_talk";
    this.motionTime = 0;

    const skinMat = new THREE.MeshStandardMaterial({ color: spec.skin, roughness: 0.55 });
    const topMat = new THREE.MeshStandardMaterial({ color: spec.top, roughness: 0.78 });
    const pantsMat = new THREE.MeshStandardMaterial({ color: spec.pants, roughness: 0.85 });
    const hairMat = new THREE.MeshStandardMaterial({ color: spec.hair, roughness: 0.65 });

    // Joint spheres
    this.joints = [];
    const jointGeo = new THREE.SphereGeometry(0.045, 12, 12);
    for (let i = 0; i < 22; i++) {
      const m = new THREE.Mesh(jointGeo, i === 15 ? skinMat : topMat);
      m.castShadow = true;
      if (i === 15 || i === 20 || i === 21) m.material = skinMat;
      this.group.add(m);
      this.joints.push(m);
    }

    // Bone capsules connecting each edge
    this.bones = [];
    const unitCyl = new THREE.CylinderGeometry(1, 1, 1, 12);
    for (const [p, c] of SKELETON_EDGES) {
      let mat = topMat;
      if ([1, 2, 4, 5, 7, 8].includes(p)) mat = pantsMat;
      if (p === 18 || p === 19 || p === 9 || p === 12) mat = skinMat;
      if (p === 12 && c === 15) mat = skinMat;
      const mesh = new THREE.Mesh(unitCyl, mat);
      mesh.castShadow = true;
      this.group.add(mesh);
      this.bones.push({ p, c, mesh, r: limbRadius(p, c) });
    }

    // Stylized head group attached to joint 15
    this.headGroup = new THREE.Group();
    this.group.add(this.headGroup);
    const headMesh = new THREE.Mesh(new THREE.SphereGeometry(0.145, 22, 22), skinMat);
    headMesh.castShadow = true;
    headMesh.position.y = 0.04;
    this.headGroup.add(headMesh);

    // Hair cap
    const hairCap = new THREE.Mesh(
      new THREE.SphereGeometry(0.158, 18, 16, 0, Math.PI * 2, 0, Math.PI * 0.62),
      hairMat
    );
    hairCap.position.set(0, 0.055, -0.012);
    hairCap.rotation.x = -0.18;
    this.headGroup.add(hairCap);
    if (spec.longHair) {
      const backHair = new THREE.Mesh(new THREE.CapsuleGeometry(0.125, 0.22, 8, 14), hairMat);
      backHair.position.set(0, -0.08, -0.09);
      this.headGroup.add(backHair);
    }

    // Expressive eyes, brows, mouth
    const eyeMat = new THREE.MeshBasicMaterial({ color: 0x1b1210 });
    this.leftEye = new THREE.Mesh(new THREE.SphereGeometry(0.021, 10, 10), eyeMat);
    this.rightEye = new THREE.Mesh(new THREE.SphereGeometry(0.021, 10, 10), eyeMat);
    this.leftEye.position.set(0.052, 0.055, 0.128);
    this.rightEye.position.set(-0.052, 0.055, 0.128);
    this.headGroup.add(this.leftEye, this.rightEye);

    const browMat = new THREE.MeshBasicMaterial({ color: spec.hair });
    this.leftBrow = new THREE.Mesh(new THREE.BoxGeometry(0.055, 0.013, 0.012), browMat);
    this.rightBrow = new THREE.Mesh(new THREE.BoxGeometry(0.055, 0.013, 0.012), browMat);
    this.leftBrow.position.set(0.052, 0.095, 0.13);
    this.rightBrow.position.set(-0.052, 0.095, 0.13);
    this.headGroup.add(this.leftBrow, this.rightBrow);

    this.mouth = new THREE.Mesh(
      new THREE.CapsuleGeometry(0.014, 0.032, 6, 8),
      new THREE.MeshBasicMaterial({ color: 0xb94d63 })
    );
    this.mouth.rotation.z = Math.PI / 2;
    this.mouth.position.set(0, -0.025, 0.132);
    this.headGroup.add(this.mouth);

    if (spec.backpack) {
      this.backpack = new THREE.Mesh(
        new THREE.BoxGeometry(0.24, 0.34, 0.14),
        new THREE.MeshStandardMaterial({ color: 0x16141a, roughness: 0.9 })
      );
      this.group.add(this.backpack);
    }

    this.applyPose(this.computeProceduralPose(0, "idle_talk"), 0);
  }

  // Forward kinematics helper for procedural preview clips
  computeProceduralPose(t, clipId) {
    const rots = Array.from({ length: 22 }, () => [0, 0, 0]);
    let rx = 0, ry = 0.94, rz = 0;

    if (clipId === "confront_angry") {
      const s = Math.sin(t * 6.5);
      rots[6] = [0.12, 0.08 * Math.sin(t * 5.0), 0];
      rots[15] = [-0.06, 0.1 * Math.sin(t * 7.0), 0];
      rots[16] = [0.3 + 0.25 * s, 0, -0.85];
      rots[18] = [0.75 + 0.22 * s, 0, 0];
      rots[17] = [0.65 + 0.25 * Math.sin(t * 7.0), 0, 0.4];
      rots[19] = [0.45 + 0.3 * Math.sin(t * 7.5), 0, 0];
      rz = 0.16 * Math.sin(Math.min(1, t * 0.6) * Math.PI);
    } else if (clipId === "cry_and_leave") {
      const sob = Math.sin(t * 10);
      const turn = Math.min(1, Math.max(0, (t - 1.6) / 0.8));
      rots[0] = [0, Math.PI * turn, 0];
      rots[6] = [0.22 * (1 - 0.5 * turn) + 0.04 * sob, 0, 0];
      rots[15] = [0.32 * (1 - 0.5 * turn) + 0.05 * sob, 0, 0];
      const cry = 1 - turn;
      rots[16] = [0.95 * cry, 0, -0.45 - 0.78 * turn];
      rots[18] = [1.5 * cry + 0.25 * turn, 0, -0.35 * cry];
      rots[17] = [0.95 * cry, 0, 0.45 + 0.78 * turn];
      rots[19] = [1.5 * cry + 0.25 * turn, 0, 0.35 * cry];
      const stride = turn > 0.5 ? Math.sin(t * 5.2) : 0;
      rots[1] = [0.38 * stride, 0, 0];
      rots[2] = [-0.38 * stride, 0, 0];
      rz = -0.38 * turn;
    } else if (clipId === "hand_notebook_shy") {
      const reach = 0.65 + 0.35 * Math.sin(t * 1.9);
      rots[6] = [0.08 * reach, -0.08, 0];
      rots[15] = [0.1 + 0.1 * Math.sin(t * 3.4), -0.1 * Math.sin(t * 1.6), 0.05];
      rots[16] = [0.55 + 0.42 * reach, 0, -0.95 + 0.35 * reach];
      rots[18] = [0.85 + 0.22 * reach, 0, -0.22 * reach];
      rots[17] = [0.55 + 0.42 * reach, 0, 0.95 - 0.35 * reach];
      rots[19] = [0.85 + 0.22 * reach, 0, 0.22 * reach];
      rz = 0.1 * reach;
    } else if (clipId === "turn_away_jealous") {
      rots[0] = [0, -0.55, 0];
      rots[15] = [0.04, 0.4, -0.05];
      rots[16] = [0.55, 0, -0.68];
      rots[18] = [1.08, 0, -0.62];
      rots[17] = [0.55, 0, 0.68];
      rots[19] = [1.08, 0, 0.62];
    } else if (clipId === "hold_hands_happy") {
      const b = Math.sin(t * 4.2);
      rots[6] = [-0.04 + 0.03 * b, 0, 0];
      rots[15] = [-0.04 + 0.05 * Math.sin(t * 2.8), 0.06 * Math.sin(t * 1.7), 0.05];
      rots[16] = [0.1, 0, -1.25];
      rots[18] = [0.22, 0, 0];
      rots[17] = [0.75, 0, 0.52];
      rots[19] = [0.35 + 0.1 * b, 0, 0];
      ry = 0.94 + 0.014 * Math.abs(b);
    } else if (clipId === "grab_wrist_stop") {
      const l = 0.75 + 0.25 * Math.sin(t * 3.0);
      rots[6] = [0.18 * l, -0.14 * l, 0];
      rots[16] = [-0.15, 0, -1.18];
      rots[18] = [0.25, 0, 0];
      rots[17] = [1.18 * l, 0, 0.22];
      rots[19] = [0.18, 0, 0];
      rz = 0.22 * l;
    } else {
      // idle_talk
      rx = 0.03 * Math.sin(t * 1.8);
      rots[6] = [0.025 * Math.sin(t * 2.2), 0.05 * Math.sin(t * 1.5), 0];
      rots[15] = [0.04 * Math.sin(t * 2.8), 0.06 * Math.sin(t * 1.6), 0.02 * Math.sin(t * 2.0)];
      rots[16] = [0.05, 0, -1.24];
      rots[18] = [0.3 + 0.1 * Math.sin(t * 2.8), 0, 0];
      const talkAmp = this.speaking ? 0.25 : 0.08;
      rots[17] = [0.2 + talkAmp * Math.sin(t * 4.4), 0, 1.0 - 0.15 * Math.abs(Math.sin(t * 3.2))];
      rots[19] = [0.55 + talkAmp * Math.sin(t * 5.1), 0, 0];
    }

    const pos = Array(22);
    const wRot = Array(22);
    pos[0] = [rx, ry, rz];
    wRot[0] = rots[0];
    for (let j = 1; j < 22; j++) {
      const p = PARENTS[j];
      const [prx, pry, prz] = wRot[p];
      const off = rotXYZ(REST_OFFSETS[j], prx, pry, prz);
      pos[j] = [pos[p][0] + off[0], pos[p][1] + off[1], pos[p][2] + off[2]];
      wRot[j] = [prx + rots[j][0], pry + rots[j][1], prz + rots[j][2]];
    }
    return pos;
  }

  applyPose(frames22, t) {
    for (let i = 0; i < 22; i++) {
      this.joints[i].position.set(frames22[i][0], frames22[i][1], frames22[i][2]);
    }
    const up = new THREE.Vector3(0, 1, 0);
    const vA = new THREE.Vector3();
    const vB = new THREE.Vector3();
    const dir = new THREE.Vector3();
    for (const b of this.bones) {
      vA.set(...frames22[b.p]);
      vB.set(...frames22[b.c]);
      dir.subVectors(vB, vA);
      const len = Math.max(0.001, dir.length());
      b.mesh.position.addVectors(vA, vB).multiplyScalar(0.5);
      b.mesh.scale.set(b.r, len, b.r);
      b.mesh.quaternion.setFromUnitVectors(up, dir.normalize());
    }

    // Head follows neck -> head direction
    const neck = frames22[12];
    const head = frames22[15];
    this.headGroup.position.set(head[0], head[1], head[2]);
    this.headGroup.rotation.y = (head[0] - neck[0]) * 1.8;
    this.headGroup.rotation.x = Math.max(-0.45, Math.min(0.45, (head[2] - neck[2]) * 2.2));

    if (this.backpack) {
      const sp = frames22[6];
      this.backpack.position.set(sp[0], sp[1] + 0.04, sp[2] - 0.17);
    }

    // Facial expressions + blinking + lip-sync
    const blink = Math.sin(t * 1.7 + this.spec.homeX) > 0.985 ? 0.15 : 1.0;
    this.leftEye.scale.y = blink;
    this.rightEye.scale.y = blink;

    if (this.emotion === "angry" || this.emotion === "jealous" || this.emotion === "defensive") {
      this.leftBrow.rotation.z = -0.32;
      this.rightBrow.rotation.z = 0.32;
      this.mouth.scale.set(0.95, 0.85, 1);
    } else if (this.emotion === "crying" || this.emotion === "shocked") {
      this.leftBrow.rotation.z = 0.32;
      this.rightBrow.rotation.z = -0.32;
      this.mouth.scale.set(0.9, 1.8, 1);
    } else if (this.emotion === "happy" || this.emotion === "shy" || this.emotion === "gentle") {
      this.leftBrow.rotation.z = 0.1;
      this.rightBrow.rotation.z = -0.1;
      this.mouth.scale.set(1.25, 0.9, 1);
    } else {
      this.leftBrow.rotation.z = 0;
      this.rightBrow.rotation.z = 0;
      this.mouth.scale.set(1.0, 0.9, 1);
    }

    if (this.speaking) {
      this.mouth.scale.y *= 1.0 + 1.15 * Math.abs(Math.sin(t * 14.0));
    }
  }

  update(dt, customClips) {
    this.motionTime += dt;
    const loaded = customClips.get(this.motionClipId);
    if (loaded && loaded.frames && loaded.frames.length > 0) {
      const fps = loaded.fps || 20;
      const idx = Math.floor(this.motionTime * fps) % loaded.frames.length;
      this.applyPose(loaded.frames[idx], this.motionTime);
    } else {
      const pose = this.computeProceduralPose(this.motionTime, this.motionClipId);
      this.applyPose(pose, this.motionTime);
    }
  }
}

function rotXYZ(v, rx, ry, rz) {
  let [x, y, z] = v;
  if (rx) {
    const c = Math.cos(rx), s = Math.sin(rx);
    [y, z] = [y * c - z * s, y * s + z * c];
  }
  if (ry) {
    const c = Math.cos(ry), s = Math.sin(ry);
    [x, z] = [x * c + z * s, -x * s + z * c];
  }
  if (rz) {
    const c = Math.cos(rz), s = Math.sin(rz);
    [x, y] = [x * c - y * s, x * s + y * c];
  }
  return [x, y, z];
}

const characters = {
  aanya: new CharacterRig("aanya", CHARACTER_SPECS.aanya),
  rohan: new CharacterRig("rohan", CHARACTER_SPECS.rohan),
  ranbir: new CharacterRig("ranbir", CHARACTER_SPECS.ranbir),
};

const customClips = new Map();

// -------------------- Episode State Engine --------------------
let episode = null;
let currentScene = null;
let beatIdx = 0;
let stats = {};
let paused = false;
let voiceEnabled = true;
let activeSpeaker = "aanya";
let toastTimer = null;
let meterTimer = null;

const el = (id) => document.getElementById(id);

function clampStat(v) {
  return Math.max(0, Math.min(100, Math.round(v)));
}

function renderSidebarStats() {
  const wrap = el("sidebar-stats");
  wrap.innerHTML = "";
  const colors = { rohan_jealousy: "#22c55e", ranbir_interest: "#f59e0b", confidence: "#e13b64" };
  for (const [key, val] of Object.entries(stats)) {
    const label = key.replace(/_/g, " ").replace(/\b\w/g, (m) => m.toUpperCase());
    const row = document.createElement("div");
    row.className = "stat-row";
    row.innerHTML = `
      <div class="stat-row-top"><span>${label}</span><strong>${val}/100</strong></div>
      <div class="stat-bar"><div class="stat-bar-fill" style="width:${val}%;background:${colors[key] || "#e13b64"}"></div></div>
    `;
    wrap.appendChild(row);
  }
}

function showToast(text) {
  if (!text) return;
  el("toast-text").textContent = text;
  el("toast-banner").classList.remove("hidden");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el("toast-banner").classList.add("hidden"), 2600);
}

function showMeter(label, val) {
  el("meter-label").textContent = label;
  el("meter-value").textContent = `${val}/100`;
  el("meter-fill").style.width = `${val}%`;
  el("floating-meter").classList.remove("hidden");
  clearTimeout(meterTimer);
  meterTimer = setTimeout(() => el("floating-meter").classList.add("hidden"), 2800);
}

function speakLine(text) {
  if (!voiceEnabled || !("speechSynthesis" in window) || !text || text === "...") return;
  window.speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text);
  u.lang = "hi-IN";
  u.rate = 1.02;
  window.speechSynthesis.speak(u);
}

function setCamera(presetKey) {
  const preset = CAMERA_PRESETS[presetKey] || CAMERA_PRESETS.two_shot;
  targetCamPos.copy(preset.pos);
  targetLookAt.copy(preset.look);
}

function updateMotionInspector(clipId, promptText) {
  el("meta-clip-id").textContent = clipId || "idle_talk";
  el("meta-clip-source").textContent = customClips.has(clipId)
    ? customClips.get(clipId).source || "momask_json"
    : "procedural";
  el("meta-action-prompt").textContent = promptText || "—";
  document.querySelectorAll(".chip").forEach((ch) => {
    ch.classList.toggle("active", ch.dataset.clip === clipId);
  });
}

const preloadedVideos = new Set();

function preloadVideo(url) {
  if (!url || preloadedVideos.has(url)) return;
  preloadedVideos.add(url);
  const v = document.createElement("video");
  v.preload = "auto";
  v.src = url;
}

function preloadUpcoming() {
  if (!currentScene || !episode) return;
  const nextBeatObj = currentScene.beats[beatIdx + 1];
  if (nextBeatObj?.video_url) preloadVideo(nextBeatObj.video_url);
  const nextIds = [];
  if (currentScene.next_scene) nextIds.push(currentScene.next_scene);
  if (currentScene.choice?.options) {
    for (const opt of currentScene.choice.options) {
      if (opt.next_scene) nextIds.push(opt.next_scene);
    }
  }
  for (const sid of nextIds) {
    const sc = episode.scenes.find((s) => s.scene_id === sid);
    if (sc?.beats?.[0]?.video_url) preloadVideo(sc.beats[0].video_url);
  }
}

let libraryManifest = null;

async function preloadReusableLibrary() {
  try {
    const res = await fetch("./library/library_manifest.json");
    if (!res.ok) return false;
    libraryManifest = await res.json();
    // Warm browser cache for instant zero-lag emotion switching
    for (const chMap of Object.values(libraryManifest.characters || {})) {
      for (const rel of Object.values(chMap)) {
        const img = new Image();
        img.src = `./library/${rel}`;
      }
    }
    return true;
  } catch (_) {
    return false;
  }
}

function showLibraryStillForBeat(beat) {
  const imgEl = el("library-frame");
  if (!imgEl) return false;
  if (!libraryManifest) {
    imgEl.classList.add("hidden");
    return false;
  }
  const chMap = libraryManifest.characters?.[beat.speaker];
  const emo = beat.emotion || "neutral";
  const rel = chMap?.[emo] || chMap?.neutral || Object.values(chMap || {})[0];
  if (!rel) {
    imgEl.classList.add("hidden");
    return false;
  }
  imgEl.src = `./library/${rel}`;
  imgEl.classList.remove("hidden", "fx-shake", "fx-cry");
  void imgEl.offsetWidth; // restart CSS animation cleanly
  if (emo === "angry" || emo === "shocked" || emo === "jealous") {
    imgEl.classList.add("fx-shake");
  } else if (emo === "crying" || emo === "sad") {
    imgEl.classList.add("fx-cry");
  }
  return true;
}

function playBeatVideoOrFallback(beat) {
  const vid = el("clip-video");
  const imgEl = el("library-frame");
  // Priority 1: Reusable crisp WebP library (if beat has no MP4 OR MP4 fails)
  const hasLib = showLibraryStillForBeat(beat);
  if (!vid) return false;
  if (!beat.video_url) {
    vid.pause();
    vid.classList.add("hidden");
    return false;
  }
  if ("speechSynthesis" in window) window.speechSynthesis.cancel();
  vid.onerror = () => {
    vid.classList.add("hidden");
    if (!hasLib) speakLine(beat.line);
  };
  vid.oncanplay = () => {
    vid.classList.remove("hidden");
    if (imgEl) imgEl.classList.add("hidden");
  };
  vid.muted = !voiceEnabled;
  vid.src = beat.video_url;
  vid.currentTime = 0;
  vid.play().catch(() => {
    vid.classList.add("hidden");
    speakLine(beat.line);
  });
  return true;
}

function applyBeat(beat) {
  activeSpeaker = beat.speaker || "aanya";
  for (const [id, rig] of Object.entries(characters)) {
    rig.speaking = id === activeSpeaker && beat.line && beat.line !== "...";
    if (id !== activeSpeaker) {
      rig.emotion = "neutral";
      rig.motionClipId = "idle_talk";
    }
  }
  const rig = characters[activeSpeaker];
  if (rig) {
    rig.emotion = beat.emotion || "neutral";
    rig.motionClipId = beat.motion_clip_id || "idle_talk";
    rig.motionTime = 0;
  }

  const spec = CHARACTER_SPECS[activeSpeaker] || { name: activeSpeaker, badgeColor: "#fff" };
  el("speaker-badge").textContent = spec.name;
  el("speaker-badge").style.color = spec.badgeColor;
  el("emotion-tag").textContent = beat.emotion || "neutral";
  el("dialogue-text").textContent = beat.line || "";
  setCamera(beat.camera || "two_shot");
  updateMotionInspector(beat.motion_clip_id, beat.video_motion_prompt || beat.action_prompt);

  if (beat.pill) {
    el("stat-pill-text").textContent = beat.pill;
    el("stat-pill").classList.remove("hidden");
  }
  if (beat.toast) showToast(beat.toast);
  if (beat.meter && beat.meter.stat) {
    stats[beat.meter.stat] = clampStat((stats[beat.meter.stat] || 0) + (beat.meter.delta || 0));
    showMeter(beat.meter.label || beat.meter.stat, stats[beat.meter.stat]);
    renderSidebarStats();
  }

  // Progress dots & bar
  const dotsWrap = el("progress-dots");
  dotsWrap.innerHTML = "";
  const totalBeats = currentScene.beats.length;
  for (let i = 0; i < totalBeats; i++) {
    const d = document.createElement("span");
    d.className = "dot" + (i === beatIdx ? " active" : "");
    dotsWrap.appendChild(d);
  }
  const sceneIdx = Math.max(0, episode.scenes.findIndex((s) => s.scene_id === currentScene.scene_id));
  const pct = ((sceneIdx + (beatIdx + 1) / Math.max(1, totalBeats)) / Math.max(1, episode.scenes.length)) * 100;
  el("timeline-fill").style.width = `${Math.min(100, pct)}%`;

  const usedVideo = playBeatVideoOrFallback(beat);
  if (!usedVideo) speakLine(beat.line);
  preloadUpcoming();
}

function showChoice(choice) {
  el("choice-title").textContent = choice.prompt || "What will you do?";
  const wrap = el("choice-buttons");
  wrap.innerHTML = "";
  for (const opt of choice.options) {
    const btn = document.createElement("button");
    btn.className = "choice-btn";
    btn.innerHTML = `<span class="choice-key">${opt.key || "•"}</span><span>${opt.label}</span>`;
    btn.onclick = () => {
      el("choice-overlay").classList.add("hidden");
      if (opt.stat_delta) {
        for (const [k, d] of Object.entries(opt.stat_delta)) {
          stats[k] = clampStat((stats[k] || 0) + d);
        }
        renderSidebarStats();
      }
      if (opt.ending) {
        showEnding(opt.ending);
      } else if (opt.next_scene) {
        goToScene(opt.next_scene);
      }
    };
    wrap.appendChild(btn);
  }
  el("choice-overlay").classList.remove("hidden");
}

function showEnding(text) {
  el("end-summary").innerHTML =
    `<p>${text}</p><p style="margin-top:8px;opacity:0.8">Rohan Jealousy: ${stats.rohan_jealousy ?? 0}/100 • Ranbir Interest: ${stats.ranbir_interest ?? 0}/100</p>`;
  el("end-overlay").classList.remove("hidden");
  el("timeline-fill").style.width = "100%";
}

function goToScene(sceneId) {
  currentScene = episode.scenes.find((s) => s.scene_id === sceneId) || episode.scenes[0];
  beatIdx = 0;
  if (currentScene && currentScene.beats.length > 0) {
    applyBeat(currentScene.beats[0]);
  }
}

function nextBeat() {
  if (!currentScene) return;
  if (beatIdx + 1 < currentScene.beats.length) {
    beatIdx++;
    applyBeat(currentScene.beats[beatIdx]);
  } else if (currentScene.choice) {
    showChoice(currentScene.choice);
  } else if (currentScene.next_scene) {
    goToScene(currentScene.next_scene);
  } else {
    showEnding("Thanks for playing the Kavana Studio prototype!");
  }
}

function restartEpisode() {
  if (!episode) return;
  stats = { ...(episode.initial_stats || {}) };
  el("choice-overlay").classList.add("hidden");
  el("end-overlay").classList.add("hidden");
  el("stat-pill").classList.add("hidden");
  renderSidebarStats();
  goToScene(episode.start_scene || episode.scenes[0].scene_id);
}

// -------------------- UI Wiring --------------------
el("btn-next").onclick = nextBeat;
el("btn-restart").onclick = restartEpisode;
el("btn-replay-end").onclick = restartEpisode;
el("btn-pause").onclick = () => {
  paused = !paused;
  el("btn-pause").textContent = paused ? "▶" : "⏸";
  const vid = el("clip-video");
  if (vid && !vid.classList.contains("hidden")) {
    if (paused) vid.pause();
    else vid.play().catch(() => {});
  }
};
el("btn-voice").onclick = () => {
  voiceEnabled = !voiceEnabled;
  el("btn-voice").textContent = voiceEnabled ? "🔊" : "🔇";
  const vid = el("clip-video");
  if (vid) vid.muted = !voiceEnabled;
  if (!voiceEnabled && "speechSynthesis" in window) window.speechSynthesis.cancel();
};
if (el("clip-video")) {
  el("clip-video").onended = () => {
    if (!paused) nextBeat();
  };
}

// Quick action chips
const quickWrap = el("quick-motions");
for (const clipId of QUICK_CLIPS) {
  const b = document.createElement("button");
  b.className = "chip";
  b.dataset.clip = clipId;
  b.textContent = clipId.replace(/_/g, " ");
  b.onclick = () => {
    const rig = characters[activeSpeaker];
    if (rig) {
      rig.motionClipId = clipId;
      rig.motionTime = 0;
      updateMotionInspector(clipId, `Previewing "${clipId}" on ${activeSpeaker}`);
    }
  };
  quickWrap.appendChild(b);
}

// Upload custom MoMask 22-joint JSON
el("motion-file-input").onchange = async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  try {
    const data = JSON.parse(await file.text());
    const id = data.clip_id || file.name.replace(/\.json$/i, "");
    customClips.set(id, data);
    const rig = characters[activeSpeaker];
    if (rig) {
      rig.motionClipId = id;
      rig.motionTime = 0;
    }
    updateMotionInspector(id, data.prompt || "Loaded custom MoMask motion");
    showToast(`Loaded motion: ${id}`);
  } catch (err) {
    showToast("Invalid motion JSON file");
  }
};

// Upload custom Episode JSON (from Step 3 Story/Conversation AI)
el("episode-file-input").onchange = async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  try {
    episode = JSON.parse(await file.text());
    restartEpisode();
    showToast(`Loaded episode: ${episode.title || episode.episode_id}`);
  } catch (err) {
    showToast("Invalid episode JSON file");
  }
};

// Resize handler
function handleResize() {
  const frame = el("phone-frame");
  const w = frame.clientWidth || 360;
  const h = frame.clientHeight || 640;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
window.addEventListener("resize", handleResize);
handleResize();

// Animation loop
let lastTs = performance.now();
function animate(ts) {
  requestAnimationFrame(animate);
  const dt = Math.min(0.05, (ts - lastTs) / 1000);
  lastTs = ts;

  if (!paused) {
    for (const rig of Object.values(characters)) rig.update(dt, customClips);
  }
  camera.position.lerp(targetCamPos, 0.08);
  currentLookAt.lerp(targetLookAt, 0.08);
  camera.lookAt(currentLookAt);
  renderer.render(scene, camera);
}
requestAnimationFrame(animate);

async function preloadMoMaskLibrary() {
  const dirs = ["./motions/motions", "./motions/motions_custom"];
  let loadedCount = 0;
  for (const dir of dirs) {
    try {
      const mRes = await fetch(`${dir}/manifest.json`);
      if (!mRes.ok) continue;
      const manifest = await mRes.json();
      for (const item of manifest.clips || []) {
        const cRes = await fetch(`${dir}/${item.json_file}`);
        if (!cRes.ok) continue;
        const clipData = await cRes.json();
        customClips.set(item.clip_id, clipData);
        loadedCount++;
      }
    } catch (_) {
      // Optional local folder; ignore if missing
    }
  }
  return loadedCount;
}

function resolveEpisodeMediaUrls(epData, basePrefix) {
  for (const sc of epData.scenes || []) {
    for (const b of sc.beats || []) {
      if (b.video_url && !b.video_url.startsWith("http") && !b.video_url.startsWith("./") && !b.video_url.startsWith("/")) {
        b.video_url = `${basePrefix}${b.video_url}`;
      }
      if (b.audio_url && !b.audio_url.startsWith("http") && !b.audio_url.startsWith("./") && !b.audio_url.startsWith("/")) {
        b.audio_url = `${basePrefix}${b.audio_url}`;
      }
    }
  }
  return epData;
}

// Boot with real 9:16 MP4 episode (falls back to 3D sample episode)
(async function boot() {
  try {
    const [, hasLib, epVideoRes] = await Promise.all([
      preloadMoMaskLibrary(),
      preloadReusableLibrary(),
      fetch("./ep01/episode_playable.json").catch(() => null),
    ]);
    if (epVideoRes && epVideoRes.ok) {
      episode = resolveEpisodeMediaUrls(await epVideoRes.json(), "./ep01/");
      restartEpisode();
      showToast(hasLib ? "Loaded EP01 + Pixar WebP library!" : "Loaded EP01 9:16 MP4 video episode!");
      return;
    }
    const epRes = await fetch("./episode_sample.json");
    episode = await epRes.json();
    restartEpisode();
  } catch (err) {
    el("dialogue-text").textContent = "Run via a local server (e.g. npx serve) or upload episode_sample.json.";
  }
})();

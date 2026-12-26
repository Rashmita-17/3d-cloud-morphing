/**
 * Procedural 3D mathematical generators for:
 *  1) High-detail pink lily flower point cloud (6 curved, flared petals with ruffled edges,
 *     throat nectar glow, rose freckles, central golden stamen cluster, pistil & pollen aura).
 *  2) Undulating 3D blue nebula cloud (layered swirling volumetric filaments & violet highlights).
 *  3) Allocation-free 3D curl-like turbulence helper for 60 FPS particle physics.
 */

export interface ParticleCloudData {
  positions: Float32Array;
  colors: Float32Array;
  sizes: Float32Array;
  phases: Float32Array;
  scatterDirs: Float32Array;
  /** 0 = petal, 1 = stamen/anther, 2 = calyx/stem, 3 = pollen aura */
  kinds: Uint8Array;
}

export interface TargetCloudData {
  positions: Float32Array;
  colors: Float32Array;
  sizes: Float32Array;
}

/** Deterministic PRNG (Mulberry32) so shapes look artfully balanced on every load */
function createRng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function hexToLinearRgb(hex: number): [number, number, number] {
  return [
    ((hex >> 16) & 255) / 255,
    ((hex >> 8) & 255) / 255,
    (hex & 255) / 255,
  ];
}

// Palette constants
const COL_LILY_DEEP = hexToLinearRgb(0xff3e9d); // Vibrant rose-magenta midrib / freckles
const COL_LILY_PINK = hexToLinearRgb(0xff6ec7); // Core luminous pink
const COL_LILY_SOFT = hexToLinearRgb(0xffa6dd); // Mid-petal transition
const COL_LILY_BLUSH = hexToLinearRgb(0xffe4f2); // Ruffled edges & recurved tips
const COL_LILY_WHITE = hexToLinearRgb(0xfff5fa); // Edge sparkles
const COL_LILY_GOLD = hexToLinearRgb(0xffd166); // Golden center / stamens
const COL_ANTHER_AMBER = hexToLinearRgb(0xffa600); // Rich glowing anther dust
const COL_STEM_ROSE = hexToLinearRgb(0xd98ab8); // Ethereal soft rose-champagne stem/calyx

const COL_NEBULA_CYAN = hexToLinearRgb(0x00d4ff); // Electric cyan wisps
const COL_NEBULA_BLUE = hexToLinearRgb(0x3a86ff); // Cobalt luminous cloud core
const COL_NEBULA_VIOLET = hexToLinearRgb(0x8b5cf6); // Electric violet highlights
const COL_NEBULA_MAGENTA = hexToLinearRgb(0xb86bff); // Soft iridescent crest highlight

function writeColor(
  out: Float32Array,
  idx: number,
  c1: [number, number, number],
  c2: [number, number, number],
  t: number,
  boost = 1.0
): void {
  const k = clamp01(t);
  const o = idx * 3;
  out[o] = clamp01(lerp(c1[0], c2[0], k) * boost);
  out[o + 1] = clamp01(lerp(c1[1], c2[1], k) * boost);
  out[o + 2] = clamp01(lerp(c1[2], c2[2], k) * boost);
}

/**
 * Generates an unmistakable, sculptural 3D Asiatic/Oriental Lily flower.
 * Built with stem/throat axis along +Y so tilting it toward the camera reveals
 * both the 6-pointed star silhouette and the lush trumpet cup + curved stamens.
 */
export function generateLilyCloud(count: number): ParticleCloudData {
  const rng = createRng(20261226);

  const positions = new Float32Array(count * 3);
  const colors = new Float32Array(count * 3);
  const sizes = new Float32Array(count);
  const phases = new Float32Array(count);
  const scatterDirs = new Float32Array(count * 3);
  const kinds = new Uint8Array(count);

  const petalBudget = Math.floor(count * 0.81);
  const stamenBudget = Math.floor(count * 0.105);
  const calyxBudget = Math.floor(count * 0.04);
  const pollenBudget = count - petalBudget - stamenBudget - calyxBudget;

  let ptr = 0;

  const setParticle = (
    x: number,
    y: number,
    z: number,
    r: number,
    g: number,
    b: number,
    size: number,
    kind: number
  ) => {
    const o = ptr * 3;
    positions[o] = x;
    positions[o + 1] = y;
    positions[o + 2] = z;

    colors[o] = clamp01(r);
    colors[o + 1] = clamp01(g);
    colors[o + 2] = clamp01(b);

    sizes[ptr] = size;
    phases[ptr] = rng();
    kinds[ptr] = kind;

    // Precompute outward radial + slight helical swirl vector for scatter bursts
    const len = Math.sqrt(x * x + y * y + z * z) + 0.001;
    const rx = x / len;
    const ry = y / len;
    const rz = z / len;
    // Cross with +Y for spiral swirl
    const sx = -rz * 0.55 + rx * 0.82 + (rng() - 0.5) * 0.35;
    const sy = ry * 0.72 + (rng() - 0.5) * 0.45;
    const sz = rx * 0.55 + rz * 0.82 + (rng() - 0.5) * 0.35;
    const sLen = Math.sqrt(sx * sx + sy * sy + sz * sz) + 0.001;
    scatterDirs[o] = sx / sLen;
    scatterDirs[o + 1] = sy / sLen;
    scatterDirs[o + 2] = sz / sLen;

    ptr++;
  };

  // --- 1. Six curved, flared lily petals (3 outer tepals + 3 inner tepals) ---
  const basePerPetal = Math.floor(petalBudget / 6);
  for (let p = 0; p < 6; p++) {
    const isOuter = p % 2 === 0;
    const petalCount = p === 5 ? petalBudget - basePerPetal * 5 : basePerPetal;
    const azimuthBase = (p * Math.PI) / 3 + (isOuter ? 0 : 0.015);
    const cosA = Math.cos(azimuthBase);
    const sinA = Math.sin(azimuthBase);

    // Subtle natural organic asymmetry per petal
    const petalLength = isOuter ? 2.18 : 2.02;
    const maxWidth = isOuter ? 0.66 : 0.56;
    const openAngleBase = isOuter ? 0.32 : 0.24;
    const openAngleSpan = isOuter ? 1.66 : 1.44;
    const recurveStart = isOuter ? 0.48 : 0.54;
    const rufflePhase = p * 1.9 + (isOuter ? 0.3 : 1.4);

    for (let i = 0; i < petalCount; i++) {
      const mode = rng();
      let u: number;
      let v: number;
      let isEdge = false;
      let isVein = false;
      let isSpot = false;

      if (mode < 0.27) {
        // Dense luminous outer margin highlights -> razor-sharp lily silhouette
        isEdge = true;
        u = Math.pow(rng(), 0.78);
        const side = rng() < 0.5 ? -1 : 1;
        v = side * (0.86 + Math.pow(rng(), 0.65) * 0.14);
      } else if (mode < 0.38) {
        // Delicate central midrib & radiating longitudinal veins
        isVein = true;
        u = Math.pow(rng(), 0.85);
        const veinIdx = Math.floor(rng() * 5) - 2; // -2, -1, 0, 1, 2
        if (veinIdx === 0) {
          v = (rng() - 0.5) * 0.06;
        } else {
          v = veinIdx * 0.28 + (rng() - 0.5) * 0.04;
        }
      } else if (mode < 0.44) {
        // Iconic Oriental lily rose-magenta throat freckles/papillae
        isSpot = true;
        u = 0.07 + rng() * 0.36;
        v = (rng() - 0.5) * 1.15;
      } else {
        // Full sculpted petal surface (slightly fuller around mid-belly)
        u = Math.pow(rng(), 0.84);
        const rawV = rng() * 2 - 1;
        v = Math.sign(rawV) * Math.pow(Math.abs(rawV), 0.88);
      }

      // Lanceolate lily tepal width profile: narrow throat -> lush belly -> pointed tip
      const belly = Math.sin(Math.pow(u, 0.72) * Math.PI);
      const tipTaper = Math.pow(Math.max(1 - u, 0), 0.45);
      const widthAtU = maxWidth * (0.14 + 0.96 * belly) * (0.28 + 0.72 * tipTaper);
      const halfW = widthAtU * v;

      // Graceful outward trumpet flare + classic reflexed lily curl near tip
      const recurve =
        u > recurveStart
          ? Math.pow((u - recurveStart) / (1 - recurveStart), 1.85) *
            (isOuter ? 0.52 : 0.38)
          : 0;
      const theta = openAngleBase + Math.pow(u, 1.12) * openAngleSpan + recurve;

      // Spine radius & height with gentle S-curve arch
      const arc = petalLength * u;
      const spineR = 0.08 + arc * Math.sin(theta * 0.82) * 1.06;
      const spineY = -0.34 + arc * Math.cos(theta * 0.78) * 1.02 - recurve * 0.42;

      // Transverse petal cupping + longitudinal midrib groove
      const cup =
        -0.16 * (1 - v * v) * Math.sin(u * Math.PI * 0.92) +
        0.045 * Math.exp(-Math.abs(v) * 6.0) * (1 - u * 0.6);

      // Subtle wavy / ruffled outer margin characteristic of real lilies
      const edgeWeight = Math.pow(Math.abs(v), 1.65) * Math.sin(u * Math.PI);
      const ruffle =
        (isOuter ? 0.095 : 0.085) *
          edgeWeight *
          Math.sin(u * 14.5 + rufflePhase + v * 1.8) +
        0.03 * edgeWeight * Math.cos(u * 23.0 - rufflePhase * 1.3);

      // Micro-thickness jitter for silky volumetric translucency
      const jitter = isEdge ? 0.012 : 0.022;
      const localR = spineR + cup * Math.sin(theta) + ruffle * 0.45 + (rng() - 0.5) * jitter;
      const localY = spineY - cup * Math.cos(theta) + ruffle + (rng() - 0.5) * jitter;
      const localT = halfW + (rng() - 0.5) * jitter;

      const x = localR * cosA - localT * sinA;
      const z = localR * sinA + localT * cosA;
      const y = localY;

      // Botanical lily gradient: golden throat -> vibrant pink midrib -> soft blush-white margins & tips
      let r: number;
      let g: number;
      let b: number;
      let size: number;

      if (u < 0.13) {
        // Luminous golden-nectar glow radiating gently from throat
        const gt = clamp01(u / 0.13);
        r = lerp(COL_LILY_GOLD[0], COL_LILY_PINK[0], gt);
        g = lerp(COL_LILY_GOLD[1], COL_LILY_PINK[1], gt);
        b = lerp(COL_LILY_GOLD[2], COL_LILY_PINK[2], gt);
        size = 0.058 + rng() * 0.036;
      } else if (isSpot) {
        // Deep luminous rose freckles
        r = lerp(COL_LILY_DEEP[0], COL_LILY_PINK[0], rng() * 0.35);
        g = lerp(COL_LILY_DEEP[1], COL_LILY_PINK[1], rng() * 0.35);
        b = lerp(COL_LILY_DEEP[2], COL_LILY_PINK[2], rng() * 0.35);
        size = 0.068 + rng() * 0.04;
      } else if (isEdge) {
        // Bright blush-white feathered rim
        const et = clamp01(u * 0.9 + rng() * 0.25);
        r = lerp(COL_LILY_SOFT[0], COL_LILY_WHITE[0], et);
        g = lerp(COL_LILY_SOFT[1], COL_LILY_WHITE[1], et);
        b = lerp(COL_LILY_SOFT[2], COL_LILY_WHITE[2], et);
        size = 0.052 + rng() * 0.038;
      } else {
        // Main body: rich pink center blending smoothly outward to blush-white edges & tips
        const edgeMix = Math.pow(Math.abs(v), 1.35) * 0.72 + Math.pow(u, 1.5) * 0.42;
        if (isVein && Math.abs(v) < 0.12) {
          r = lerp(COL_LILY_DEEP[0], COL_LILY_PINK[0], u * 0.6);
          g = lerp(COL_LILY_DEEP[1], COL_LILY_PINK[1], u * 0.6);
          b = lerp(COL_LILY_DEEP[2], COL_LILY_PINK[2], u * 0.6);
          size = 0.056 + rng() * 0.03;
        } else if (edgeMix < 0.52) {
          const t = clamp01(edgeMix / 0.52);
          r = lerp(COL_LILY_PINK[0], COL_LILY_SOFT[0], t);
          g = lerp(COL_LILY_PINK[1], COL_LILY_SOFT[1], t);
          b = lerp(COL_LILY_PINK[2], COL_LILY_SOFT[2], t);
          size = 0.044 + rng() * 0.036;
        } else {
          const t = clamp01((edgeMix - 0.52) / 0.48);
          r = lerp(COL_LILY_SOFT[0], COL_LILY_BLUSH[0], t);
          g = lerp(COL_LILY_SOFT[1], COL_LILY_BLUSH[1], t);
          b = lerp(COL_LILY_SOFT[2], COL_LILY_BLUSH[2], t);
          size = 0.046 + rng() * 0.034;
        }
      }

      // Slight random twinkle accent
      if (rng() > 0.94) {
        size *= 1.45;
      }

      setParticle(x, y, z, r, g, b, size, 0);
    }
  }

  // --- 2. Central glowing stamen cluster (6 filaments + oblong golden anthers + central pistil) ---
  const pistilCount = Math.floor(stamenBudget * 0.16);
  const perStamen = Math.floor((stamenBudget - pistilCount) / 6);

  for (let s = 0; s < 6; s++) {
    const sCount = s === 5 ? stamenBudget - pistilCount - perStamen * 5 : perStamen;
    const angle = (s * Math.PI) / 3 + Math.PI / 6 + (rng() - 0.5) * 0.08;
    const cosS = Math.cos(angle);
    const sinS = Math.sin(angle);
    const len = 1.18 + (s % 2) * 0.12;
    const flare = 0.48 + (s % 2) * 0.08;

    const filamentParticles = Math.floor(sCount * 0.46);
    for (let i = 0; i < sCount; i++) {
      if (i < filamentParticles) {
        // Slender curving filament
        const t = rng();
        const rRad = 0.04 + flare * Math.pow(t, 1.55) + 0.04 * Math.sin(t * Math.PI);
        const y = -0.25 + len * t;
        const j = 0.015;
        const x = rRad * cosS + (rng() - 0.5) * j;
        const z = rRad * sinS + (rng() - 0.5) * j;
        const colT = clamp01(t);
        setParticle(
          x,
          y,
          z,
          lerp(COL_LILY_BLUSH[0], COL_LILY_GOLD[0], colT),
          lerp(COL_LILY_BLUSH[1], COL_LILY_GOLD[1], colT),
          lerp(COL_LILY_BLUSH[2], COL_LILY_GOLD[2], colT),
          0.042 + rng() * 0.025,
          1
        );
      } else {
        // Lush glowing oblong anther balanced transversely at filament tip
        const tipR = 0.04 + flare;
        const tipY = -0.25 + len;
        const tipX = tipR * cosS;
        const tipZ = tipR * sinS;

        const along = (rng() * 2 - 1) * 0.15;
        const ang2 = rng() * Math.PI * 2;
        const rad = Math.sqrt(rng()) * 0.048 * Math.sqrt(Math.max(1 - (along / 0.17) ** 2, 0.15));

        // Tangential vector perpendicular to radial axis
        const tx = -sinS;
        const tz = cosS;
        const x = tipX + tx * along + cosS * Math.cos(ang2) * rad;
        const z = tipZ + tz * along + sinS * Math.cos(ang2) * rad;
        const y = tipY + Math.sin(ang2) * rad + along * 0.25;

        const warm = rng();
        setParticle(
          x,
          y,
          z,
          lerp(COL_LILY_GOLD[0], COL_ANTHER_AMBER[0], warm * 0.55),
          lerp(COL_LILY_GOLD[1], COL_ANTHER_AMBER[1], warm * 0.55),
          lerp(COL_LILY_GOLD[2], COL_ANTHER_AMBER[2], warm * 0.55),
          0.068 + rng() * 0.046,
          1
        );
      }
    }
  }

  // Central taller pistil + 3-lobed glowing stigma
  for (let i = 0; i < pistilCount; i++) {
    if (i < pistilCount * 0.55) {
      const t = rng();
      const sway = Math.sin(t * Math.PI) * 0.045;
      const x = sway + (rng() - 0.5) * 0.025;
      const z = (rng() - 0.5) * 0.025;
      const y = -0.28 + t * 1.48;
      setParticle(
        x,
        y,
        z,
        lerp(COL_LILY_BLUSH[0], COL_LILY_GOLD[0], t * 0.7),
        lerp(COL_LILY_BLUSH[1], COL_LILY_GOLD[1], t * 0.7),
        lerp(COL_LILY_BLUSH[2], COL_LILY_GOLD[2], t * 0.7),
        0.046 + rng() * 0.024,
        1
      );
    } else {
      // Soft 3-lobed stigma crown
      const lobe = Math.floor(rng() * 3);
      const a = (lobe * Math.PI * 2) / 3;
      const r = 0.045 + rng() * 0.048;
      const x = Math.cos(a) * r + (rng() - 0.5) * 0.03;
      const z = Math.sin(a) * r + (rng() - 0.5) * 0.03;
      const y = 1.2 + (rng() - 0.5) * 0.06;
      setParticle(
        x,
        y,
        z,
        lerp(COL_LILY_GOLD[0], COL_LILY_WHITE[0], 0.45),
        lerp(COL_LILY_GOLD[1], COL_LILY_WHITE[1], 0.45),
        lerp(COL_LILY_GOLD[2], COL_LILY_WHITE[2], 0.45),
        0.072 + rng() * 0.04,
        1
      );
    }
  }

  // --- 3. Ethereal calyx / short graceful curving stem below throat ---
  for (let i = 0; i < calyxBudget; i++) {
    const t = rng();
    const y = -0.28 - t * 1.15;
    const radius = t < 0.25 ? lerp(0.18, 0.08, t / 0.25) : lerp(0.08, 0.048, (t - 0.25) / 0.75);
    const ang = rng() * Math.PI * 2;
    const bendX = Math.sin(t * 2.1) * 0.14;
    const x = bendX + Math.cos(ang) * radius + (rng() - 0.5) * 0.014;
    const z = Math.sin(ang) * radius + (rng() - 0.5) * 0.014;
    setParticle(
      x,
      y,
      z,
      lerp(COL_LILY_PINK[0], COL_STEM_ROSE[0], t),
      lerp(COL_LILY_PINK[1], COL_STEM_ROSE[1], t),
      lerp(COL_LILY_PINK[2], COL_STEM_ROSE[2], t),
      0.038 + rng() * 0.025,
      2
    );
  }

  // --- 4. Floating pollen / golden-pink stardust halo ---
  for (let i = 0; i < pollenBudget; i++) {
    const a = rng() * Math.PI * 2;
    const rad = 0.7 + Math.pow(rng(), 0.7) * 2.15;
    const x = Math.cos(a) * rad;
    const z = Math.sin(a) * rad;
    const y = -0.8 + rng() * 2.5;
    const isGold = rng() < 0.48;
    const col = isGold ? COL_LILY_GOLD : COL_LILY_BLUSH;
    setParticle(
      x,
      y,
      z,
      col[0],
      col[1],
      col[2],
      0.03 + rng() * 0.052,
      3
    );
  }

  return { positions, colors, sizes, phases, scatterDirs, kinds };
}

/**
 * Generates an organic, undulating 3D blue nebula cloud (#00D4FF -> #3A86FF + electric violet).
 * Built from swirling layered filament ribbons & billowing volumetric puffs (never a generic sphere).
 */
export function generateBlueCloud(count: number): TargetCloudData {
  const rng = createRng(88442211);
  const positions = new Float32Array(count * 3);
  const colors = new Float32Array(count * 3);
  const sizes = new Float32Array(count);

  for (let i = 0; i < count; i++) {
    const mode = rng();
    let x = 0;
    let y = 0;
    let z = 0;
    let colorMix = 0;
    let violetHint = 0;
    let size = 0.05;

    if (mode < 0.62) {
      // Three sweeping, undulating spiral nebula filaments
      const arm = i % 3;
      const t = rng() * 2 - 1; // -1 .. 1 across width of cloud
      const armPhase = (arm * Math.PI * 2) / 3;
      const ribbonLen = 3.25;
      const swirl = t * 1.65;

      // Billowing cross-section using pseudo-Gaussian radial offset
      const g1 = (rng() + rng() + rng()) / 3 - 0.5;
      const g2 = (rng() + rng() + rng()) / 3 - 0.5;
      const thickness = 0.55 + 0.62 * Math.cos(t * 1.25);

      x = t * ribbonLen + g1 * 1.05;
      y =
        Math.sin(t * 2.4 + armPhase) * 0.72 +
        Math.cos(t * 4.3 + arm * 1.1) * 0.24 +
        g2 * thickness * 1.45;
      z =
        Math.cos(swirl + armPhase) * 0.92 +
        Math.sin(t * 3.1 - armPhase) * 0.36 +
        (rng() - 0.5) * thickness * 1.1;

      colorMix = clamp01(0.5 + 0.45 * Math.sin(t * 2.8 + armPhase) + g2 * 0.6);
      violetHint = clamp01((Math.abs(y) - 0.52) * 0.9 + (rng() > 0.78 ? 0.55 : 0));
      size = 0.044 + rng() * 0.052;
    } else if (mode < 0.88) {
      // Billowing multi-lobed glowing cloud core puffs
      const lobe = Math.floor(rng() * 5);
      const lobeCenters: [number, number, number][] = [
        [0, 0.05, 0],
        [-1.35, 0.28, -0.25],
        [1.38, -0.18, 0.28],
        [-0.55, -0.45, 0.52],
        [0.62, 0.46, -0.46],
      ];
      const c = lobeCenters[lobe];
      const theta = rng() * Math.PI * 2;
      const phi = Math.acos(2 * rng() - 1);
      const r = Math.pow(rng(), 0.62) * (lobe === 0 ? 1.35 : 0.98);

      x = c[0] + r * Math.sin(phi) * Math.cos(theta) * 1.28;
      y = c[1] + r * Math.sin(phi) * Math.sin(theta) * 0.76;
      z = c[2] + r * Math.cos(phi) * 0.88;

      colorMix = clamp01(r / 1.35);
      violetHint = lobe === 3 || lobe === 4 ? 0.42 + rng() * 0.45 : rng() * 0.22;
      size = 0.048 + rng() * 0.045;
    } else {
      // Delicate electric outer nebula wisps & floating stars
      const ang = rng() * Math.PI * 2;
      const rx = 2.0 + rng() * 2.25;
      const ry = 0.9 + rng() * 1.25;
      const rz = 0.8 + rng() * 1.15;
      x = Math.cos(ang) * rx;
      y = Math.sin(ang) * ry + Math.sin(x * 1.7) * 0.35;
      z = (rng() * 2 - 1) * rz;

      colorMix = rng() * 0.35;
      violetHint = rng() > 0.52 ? 0.65 : 0.05;
      size = 0.032 + rng() * 0.058;
    }

    // Apply organic warp distortion so the silhouette feels billowing & gaseous
    const warp = Math.sin(x * 1.3 + z * 1.1) * 0.18 + Math.cos(y * 1.8 - x * 0.9) * 0.12;
    y += warp;
    z += Math.sin(x * 1.6 + y * 1.2) * 0.16;

    const o = i * 3;
    positions[o] = x;
    positions[o + 1] = y;
    positions[o + 2] = z;

    // Color blend: #00D4FF cyan <-> #3A86FF cobalt blue + electric violet highlights
    let r = lerp(COL_NEBULA_CYAN[0], COL_NEBULA_BLUE[0], colorMix);
    let g = lerp(COL_NEBULA_CYAN[1], COL_NEBULA_BLUE[1], colorMix);
    let b = lerp(COL_NEBULA_CYAN[2], COL_NEBULA_BLUE[2], colorMix);

    if (violetHint > 0.08) {
      const vt = clamp01(violetHint * 0.85);
      const vCol = rng() > 0.4 ? COL_NEBULA_VIOLET : COL_NEBULA_MAGENTA;
      r = lerp(r, vCol[0], vt);
      g = lerp(g, vCol[1], vt);
      b = lerp(b, vCol[2], vt);
    }

    // Extra luminous core glow
    writeColor(colors, i, [r, g, b], [r, g, b], 0, 1.05);
    sizes[i] = size;
  }

  return { positions, colors, sizes };
}

/**
 * Lightweight, allocation-free 3D curl-like turbulence vector field.
 * Writes directly into `out[0..2]` for zero GC overhead at 60 FPS.
 */
export function computeCurlNoise(
  x: number,
  y: number,
  z: number,
  t: number,
  out: Float32Array
): void {
  const s = 0.72;
  const px = x * s + t * 0.65;
  const py = y * s - t * 0.48;
  const pz = z * s + t * 0.52;

  const dFz_dy = Math.cos(py * 1.7 + pz * 1.1) * 1.7;
  const dFy_dz = Math.cos(pz * 1.6 - px * 1.2) * 1.6;
  const dFx_dz = -Math.sin(pz * 1.5 + py * 1.3) * 1.5;
  const dFz_dx = Math.cos(px * 1.4 + pz * 1.2) * 1.4;
  const dFy_dx = -Math.sin(px * 1.8 - py * 1.1) * 1.8;
  const dFx_dy = Math.cos(py * 1.5 + px * 1.3) * 1.5;

  out[0] = (dFz_dy - dFy_dz) * 0.42;
  out[1] = (dFx_dz - dFz_dx) * 0.42;
  out[2] = (dFy_dx - dFx_dy) * 0.42;
}

// Observer-local comet display. The server supplies all physical quantities;
// this module only converts bases and rebuilds low-poly emissive geometry.
import * as THREE from "three";

const DUST_SEGMENTS = 48;
const ION_SEGMENTS = 40;
const DUST_BRIGHTNESS_SCALE = 3e-5;
const ION_BRIGHTNESS_SCALE = 4e-6;
const COMA_BRIGHTNESS_SCALE = 3e-4;

// Expand the ribbon in view space so its width always faces the camera. The
// centerline and width remain physical metre values, not screen-space sizes.
const TAIL_VERTEX = `
#include <common>
#include <logdepthbuf_pars_vertex>
attribute vec3 aTangent;
attribute float aHalfWidth;
varying vec2 vUv;
varying vec3 vEnuPosition;
void main() {
  vUv = uv;
  vEnuPosition = (modelMatrix * vec4(position, 1.0)).xyz;
  vec4 mvCenter = modelViewMatrix * vec4(position, 1.0);
  vec3 viewTangent = mat3(modelViewMatrix) * aTangent;
  vec2 along = viewTangent.xy;
  float projectedLength = length(along);
  vec2 across = projectedLength > 1e-8
    ? vec2(-along.y, along.x) / projectedLength
    : vec2(1.0, 0.0);
  float side = uv.x * 2.0 - 1.0;
  mvCenter.xy += across * side * aHalfWidth;
  gl_Position = projectionMatrix * mvCenter;
  #include <logdepthbuf_vertex>
}`;

const TAIL_FRAGMENT = `
#include <logdepthbuf_pars_fragment>
uniform vec3 uColor;
uniform vec3 uTransmittance;
uniform float uBrightness;
uniform float uIon;
varying vec2 vUv;
varying vec3 vEnuPosition;
void main() {
  // The observer is at the ENU origin. Fade each fragment independently at
  // the horizon; a tail may remain visible even when its nucleus is below it.
  float localDistance = length(vEnuPosition);
  float elevation = localDistance > 0.0 ? vEnuPosition.z / localDistance : -1.0;
  float horizonFade = smoothstep(0.0, 0.003, elevation);
  if (horizonFade <= 0.0) discard;

  float across = abs(vUv.x * 2.0 - 1.0);
  float tightness = mix(3.0, 6.0, uIon);
  float transverse = exp(-tightness * across * across)
    * (1.0 - smoothstep(0.58, 1.0, across));
  float longitudinal = smoothstep(0.0, 0.018, vUv.y)
    * pow(max(0.0, 1.0 - vUv.y), mix(1.35, 1.8, uIon));
  // Static substructure breaks the perfect triangle without frame-to-frame
  // flicker or an independent client physics clock.
  float filament = 1.0 - uIon * 0.16 *
    (0.5 + 0.5 * sin(vUv.y * 113.0 + 2.0 * sin(vUv.x * 19.0)));
  float alpha = transverse * longitudinal * horizonFade * filament;
  if (alpha <= 0.00001) discard;

  #include <logdepthbuf_fragment>
  gl_FragColor = vec4(uColor * uTransmittance * uBrightness, alpha);
}`;

// A physical-size billboard: PlaneGeometry supplies metre offsets in XY and
// the mesh translation supplies the nucleus position in the ENU scene.
const COMA_VERTEX = `
#include <common>
#include <logdepthbuf_pars_vertex>
varying vec2 vUv;
void main() {
  vUv = uv;
  vec4 mvCenter = modelViewMatrix * vec4(0.0, 0.0, 0.0, 1.0);
  mvCenter.xy += position.xy;
  gl_Position = projectionMatrix * mvCenter;
  #include <logdepthbuf_vertex>
}`;

const COMA_FRAGMENT = `
#include <logdepthbuf_pars_fragment>
uniform vec3 uColor;
uniform vec3 uTransmittance;
uniform float uBrightness;
varying vec2 vUv;
void main() {
  float r = length((vUv - 0.5) * 2.0);
  if (r >= 1.0) discard;
  float envelope = 1.0 - smoothstep(0.55, 1.0, r);
  float alpha = envelope * (exp(-3.8 * r * r) + 0.3 * exp(-18.0 * r * r));
  #include <logdepthbuf_fragment>
  gl_FragColor = vec4(uColor * uTransmittance * uBrightness, alpha);
}`;

function finiteVector(value) {
  if (!Array.isArray(value) || value.length !== 3) return null;
  if (!value.every(Number.isFinite)) return null;
  return new THREE.Vector3(value[0], value[1], value[2]);
}

function observerBasis(observer) {
  const east = finiteVector(observer?.east_world);
  const north = finiteVector(observer?.north_world);
  const zenith = finiteVector(observer?.zenith_world);
  if (!east || !north || !zenith) return null;
  if (east.lengthSq() < 1e-20 || north.lengthSq() < 1e-20 ||
      zenith.lengthSq() < 1e-20) return null;
  // Server bases are unit vectors. Normalization here only protects geometry
  // reconstruction from insignificant serialization rounding.
  east.normalize(); north.normalize(); zenith.normalize();
  return { east, north, zenith };
}

// Tail directions and curve offsets are world vectors; project them onto the
// observer's world-space E/N/U basis. direction_enu itself is already local.
function worldToEnu(value, basis, normalize = false) {
  const world = finiteVector(value);
  if (!world) return null;
  const local = new THREE.Vector3(
    world.dot(basis.east), world.dot(basis.north), world.dot(basis.zenith));
  if (normalize) {
    if (local.lengthSq() < 1e-20) return null;
    local.normalize();
  }
  return local;
}

function validTransmittance(value) {
  const transmittance = Array.isArray(value) && value.length === 3 &&
    value.every(Number.isFinite) ? value : [1, 1, 1];
  return new THREE.Vector3(...transmittance);
}

function cometMaterial(vertexShader, fragmentShader, color, brightness,
                       transmittance) {
  return new THREE.ShaderMaterial({
    uniforms: {
      uColor: { value: new THREE.Color(...color) },
      uTransmittance: { value: validTransmittance(transmittance).clone() },
      uBrightness: { value: brightness },
      uIon: { value: 0 },
    },
    vertexShader,
    fragmentShader,
    transparent: true,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    depthTest: true,
    side: THREE.DoubleSide,
    toneMapped: false,
  });
}

function decorate(mesh, body, diagnostics) {
  mesh.isCometVisual = true;
  mesh.userData = {
    isCometVisual: true,
    bodyName: body.name,
    directionEnu: [...body.direction_enu],
    physicalDistanceM: body.distance_m,
    ...diagnostics,
  };
  return mesh;
}

function makeComa(body, root, transmittance) {
  const spec = body.comet.coma;
  const radius = spec?.radius_m;
  const brightness = spec?.brightness;
  if (!Number.isFinite(radius) || radius <= 0 ||
      !Number.isFinite(brightness) || brightness <= 0) return null;
  const scaledBrightness = brightness * COMA_BRIGHTNESS_SCALE;
  const diameter = radius * 2;
  if (!Number.isFinite(scaledBrightness) || !Number.isFinite(diameter)) return null;

  const material = cometMaterial(
    COMA_VERTEX, COMA_FRAGMENT, [1.0, 0.94, 0.82], scaledBrightness,
    transmittance);
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(diameter, diameter), material);
  mesh.name = "Comet coma";
  mesh.position.copy(root);
  mesh.frustumCulled = false; // Billboard vertices are expanded in the shader.
  return decorate(mesh, body, {
    cometPart: "coma",
    physicalRadiusM: radius,
    physicalAngularRadius: Math.atan(radius / body.distance_m),
  });
}

function makeTail(body, root, basis, kind, segments, color, transmittance) {
  const spec = body.comet[kind];
  const length = spec?.length_m;
  const width = spec?.width_m;
  const brightness = spec?.brightness;
  if (!Number.isFinite(length) || length <= 0 ||
      !Number.isFinite(width) || width <= 0 ||
      !Number.isFinite(brightness) || brightness <= 0) return null;
  const scaledBrightness = brightness *
    (kind === "ion_tail" ? ION_BRIGHTNESS_SCALE : DUST_BRIGHTNESS_SCALE);
  if (!Number.isFinite(scaledBrightness)) return null;

  const direction = worldToEnu(spec.direction, basis, true);
  // An omitted curve is a straight tail; a supplied malformed curve is not.
  const curve = spec.curve_m === undefined
    ? new THREE.Vector3() : worldToEnu(spec.curve_m, basis);
  if (!direction || !curve) return null;

  const vertexCount = (segments + 1) * 2;
  const positions = new Float32Array(vertexCount * 3);
  const tangents = new Float32Array(vertexCount * 3);
  const halfWidths = new Float32Array(vertexCount);
  const uvs = new Float32Array(vertexCount * 2);
  const indices = new Uint16Array(segments * 6);
  const center = new THREE.Vector3();
  const tangent = new THREE.Vector3();

  for (let i = 0; i <= segments; i++) {
    const s = i / segments;
    // Relative vertices avoid float32 cancellation at planetary distances;
    // mesh.position=root restores center=root+dir*L*s+curve*s^2 exactly.
    center.copy(direction).multiplyScalar(length * s)
      .addScaledVector(curve, s * s);
    tangent.copy(direction).multiplyScalar(length)
      .addScaledVector(curve, 2 * s);
    if (tangent.lengthSq() < 1e-20) tangent.copy(direction);
    else tangent.normalize();
    const halfWidth = width * 0.5 * (0.06 + 0.94 * Math.pow(s, 0.7));
    if (![center.x, center.y, center.z, tangent.x, tangent.y, tangent.z,
          halfWidth].every(Number.isFinite)) return null;

    for (let side = 0; side < 2; side++) {
      const vertex = i * 2 + side;
      positions.set([center.x, center.y, center.z], vertex * 3);
      tangents.set([tangent.x, tangent.y, tangent.z], vertex * 3);
      halfWidths[vertex] = halfWidth;
      uvs[vertex * 2] = side;
      uvs[vertex * 2 + 1] = s;
    }
    if (i < segments) {
      const a = i * 2;
      indices.set([a, a + 1, a + 2, a + 1, a + 3, a + 2], i * 6);
    }
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute("aTangent", new THREE.BufferAttribute(tangents, 3));
  geometry.setAttribute("aHalfWidth", new THREE.BufferAttribute(halfWidths, 1));
  geometry.setAttribute("uv", new THREE.BufferAttribute(uvs, 2));
  geometry.setIndex(new THREE.BufferAttribute(indices, 1));
  geometry.computeBoundingSphere();

  const material = cometMaterial(
    TAIL_VERTEX, TAIL_FRAGMENT, color, scaledBrightness, transmittance);
  material.uniforms.uIon.value = kind === "ion_tail" ? 1 : 0;
  const mesh = new THREE.Mesh(geometry, material);
  mesh.name = kind === "dust_tail" ? "Comet dust tail" : "Comet ion tail";
  mesh.position.copy(root);
  mesh.frustumCulled = false; // View-space width is absent from local bounds.
  return decorate(mesh, body, {
    cometPart: kind,
    segments,
    physicalLengthM: length,
    physicalWidthM: width,
    physicalAngularRadius: Math.atan((width * 0.5) / body.distance_m),
    physicalAngularLengthRad: Math.atan(length / body.distance_m),
    physicalAngularWidthRad: Math.atan(width / body.distance_m),
  });
}

/**
 * Rebuild display meshes for one authoritative live-observation comet.
 *
 * @param {object} body Live body record with kind="comet" and body.comet data.
 * @param {object} observer Observer E/N/U basis vectors in world coordinates.
 * @param {number[]} transmittanceArray Initial RGB atmospheric transmittance.
 * @returns {THREE.Mesh[]} Meshes to add directly to SurfaceSky.worldScene.
 */
export function createCometVisuals(body, observer, transmittanceArray) {
  if (body?.kind !== "comet" || !body.comet?.active) return [];
  const direction = finiteVector(body.direction_enu);
  if (!direction || direction.lengthSq() < 1e-20 ||
      !Number.isFinite(body.distance_m) || body.distance_m <= 0) return [];
  const basis = observerBasis(observer);
  if (!basis) return [];

  direction.normalize();
  const root = direction.multiplyScalar(body.distance_m);
  if (![root.x, root.y, root.z].every(Number.isFinite)) return [];
  const transmittance = validTransmittance(transmittanceArray);
  const meshes = [];

  // Occlusion gates the coma only. Tail fragments use their own local horizon
  // test, so neither an inactive-looking nucleus nor below-horizon root skips
  // an otherwise valid tail.
  if (body.above_horizon && !body.occluded_by?.length) {
    const coma = makeComa(body, root, transmittance);
    if (coma) meshes.push(coma);
  }
  const dust = makeTail(body, root, basis, "dust_tail", DUST_SEGMENTS,
    [1.0, 0.78, 0.50], transmittance);
  if (dust) meshes.push(dust);
  const ion = makeTail(body, root, basis, "ion_tail", ION_SEGMENTS,
    [0.25, 0.55, 1.0], transmittance);
  if (ion) meshes.push(ion);
  return meshes;
}

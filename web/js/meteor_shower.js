// Deterministic, short-lived meteor display events supplied by the server.
// No orbital mechanics, random scheduling or world-clock advancement occurs here.
import * as THREE from "three";

const MAX_EVENTS = 128;
const VERTEX = `
#include <common>
#include <logdepthbuf_pars_vertex>
attribute vec3 aStart;
attribute vec3 aTravel;
attribute vec4 aTiming; // start offset, duration, angular speed, brightness
attribute float aSide;
attribute float aHead;
uniform float uTimeS;
uniform float uWindowStart;
uniform float uWindowDuration;
varying vec2 vUv;
varying vec3 vEnu;
varying float vAlpha;
void main() {
  float windowAge = mod(uTimeS-uWindowStart, uWindowDuration);
  float age = (windowAge-aTiming.x)/aTiming.y;
  float progress = clamp(age,0.0,1.0);
  float headAngle = progress*aTiming.z*aTiming.y;
  float angle = headAngle-(1.0-aHead)*min(headAngle,0.16);
  vec3 direction = normalize(aStart*cos(angle)+aTravel*sin(angle));
  vec3 side = normalize(cross(direction,aTravel));
  float width = 0.0016*(0.35+0.65*aHead);
  direction = normalize(direction+side*aSide*width);
  vUv = vec2(aSide*0.5+0.5,aHead);
  vEnu = direction;
  vAlpha = (age >= 0.0 && age <= 1.0)
    ? sqrt(max(0.0,sin(3.141592653589793*progress)))*aTiming.w*(0.35+0.65*aHead) : 0.0;
  gl_Position = projectionMatrix*modelViewMatrix*vec4(direction*100000.0,1.0);
  #include <logdepthbuf_vertex>
}`;
const FRAGMENT = `
#include <logdepthbuf_pars_fragment>
uniform vec3 uColor;
uniform float uIntensity;
varying vec2 vUv;
varying vec3 vEnu;
varying float vAlpha;
void main() {
  if(vEnu.z <= 0.0 || vAlpha <= 0.0) discard;
  float across = abs(vUv.x*2.0-1.0);
  float profile = exp(-3.0*across*across)*(1.0-smoothstep(0.65,1.0,across));
  float longitudinal = mix(0.38,1.0,vUv.y);
  float alpha = vAlpha*profile*longitudinal;
  if(alpha < 0.0001) discard;
  #include <logdepthbuf_fragment>
  gl_FragColor = vec4(uColor*uIntensity,alpha);
}`;

function validVector(value) {
  return Array.isArray(value) && value.length === 3 && value.every(Number.isFinite);
}

export class MeteorShowerRenderer {
  constructor() {
    this.scene = new THREE.Scene();
    this.mesh = null;
    this.signature = "";
    this.worldTimeS = 0;
    this.wallAtMs = performance.now();
    this.eventCount = 0;
  }

  setData(showers, worldTimeS) {
    const list = Array.isArray(showers) ? showers : [];
    const signature = JSON.stringify(list.map(s => ({
      active: s?.active === true,
      window_start_s: s?.window_start_s,
      window_duration_s: s?.window_duration_s,
      events: s?.events ?? [],
    })));
    const now = performance.now();
    if (Number.isFinite(worldTimeS) && worldTimeS !== this.worldTimeS) {
      this.worldTimeS = worldTimeS;
      this.wallAtMs = now;
    } else if (!this.mesh) {
      this.wallAtMs = now;
    }
    if (signature === this.signature) return;
    this.signature = signature;
    this._rebuild(list);
  }

  displayTime() {
    return this.worldTimeS + (performance.now()-this.wallAtMs)/1000;
  }

  _rebuild(showers) {
    this._disposeMesh();
    const events = [];
    let windowStart = 0, windowDuration = 60;
    for (const shower of showers) {
      if (!shower || shower.active !== true) continue;
      if (Number.isFinite(shower.window_start_s)) windowStart = shower.window_start_s;
      if (Number.isFinite(shower.window_duration_s) && shower.window_duration_s > 0)
        windowDuration = shower.window_duration_s;
      for (const event of shower.events ?? []) {
        if (events.length >= MAX_EVENTS) break;
        if (!event || !validVector(event.start_direction_enu) ||
            !validVector(event.travel_direction_enu)) continue;
        const timing = [event.start_s,event.duration_s,
          event.angular_speed_rad_s,event.brightness];
        if (!timing.every(Number.isFinite) || timing[1] <= 0 || timing[2] <= 0 ||
            timing[3] <= 0) continue;
        events.push({ start: event.start_direction_enu,
          travel: event.travel_direction_enu, timing });
      }
    }
    this.eventCount = events.length;
    if (!events.length) return;
    const n = events.length;
    const start = new Float32Array(n*4*3), travel = new Float32Array(n*4*3);
    const timing = new Float32Array(n*4*4), side = new Float32Array(n*4);
    const head = new Float32Array(n*4), indices = new Uint16Array(n*6);
    events.forEach((event,i) => {
      for (let j=0;j<4;j++) {
        const k=i*4+j;
        start.set(event.start,k*3); travel.set(event.travel,k*3);
        timing.set(event.timing,k*4);
        side[k] = j%2 === 0 ? -1 : 1;
        head[k] = j<2 ? 0 : 1;
      }
      const a=i*4;
      indices.set([a,a+2,a+1,a+2,a+3,a+1],i*6);
    });
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position",new THREE.BufferAttribute(new Float32Array(n*4*3),3));
    geometry.setAttribute("aStart",new THREE.BufferAttribute(start,3));
    geometry.setAttribute("aTravel",new THREE.BufferAttribute(travel,3));
    geometry.setAttribute("aTiming",new THREE.BufferAttribute(timing,4));
    geometry.setAttribute("aSide",new THREE.BufferAttribute(side,1));
    geometry.setAttribute("aHead",new THREE.BufferAttribute(head,1));
    geometry.setIndex(new THREE.BufferAttribute(indices,1));
    const material = new THREE.ShaderMaterial({
      uniforms: {
        uTimeS:{value:0},uWindowStart:{value:windowStart},
        uWindowDuration:{value:windowDuration},
        uColor:{value:new THREE.Color(1.0,0.72,0.42)},
        uIntensity:{value:0.00016},
      },
      vertexShader:VERTEX,fragmentShader:FRAGMENT,
      transparent:true,blending:THREE.AdditiveBlending,
      depthWrite:false,depthTest:false,side:THREE.DoubleSide,toneMapped:false,
    });
    this.mesh = new THREE.Mesh(geometry,material);
    this.mesh.frustumCulled=false;
    this.mesh.isMeteorShower=true;
    this.scene.add(this.mesh);
  }

  render(renderer,camera,displayTimeS = null) {
    if (!this.mesh) return;
    this.mesh.material.uniforms.uTimeS.value = displayTimeS ?? this.displayTime();
    const previous = renderer.autoClear;
    renderer.autoClear = false;       // same HDR target, after the world pass
    renderer.render(this.scene,camera);
    renderer.autoClear = previous;
  }

  _disposeMesh() {
    if (!this.mesh) return;
    this.scene.remove(this.mesh);
    this.mesh.geometry.dispose();this.mesh.material.dispose();
    this.mesh=null;this.eventCount=0;
  }

  dispose() { this._disposeMesh();this.signature=""; }
}

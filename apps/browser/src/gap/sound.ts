import type { GameEvent } from "./world";

/* A few soft notes, off until asked for. Skills climb a pentatonic scale, so a good run plays a tune. */
const scale = [523, 587, 659, 784, 880, 1047, 1175, 1319];

export class Sound {
  on = false;
  #context?: AudioContext;
  #step = 0;

  toggle() {
    this.on = !this.on;
    if (this.on) { this.#context ??= new AudioContext(); void this.#context.resume(); this.#note(659, .12); }
    return this.on;
  }

  play(event: GameEvent) {
    if (!this.on) return;
    if (event === "jump") this.#note(330, .1, 440);
    if (event === "land") this.#note(165, .07);
    if (event === "launch") this.#note(392, .35, 1047);
    if (event === "float") this.#note(587, .4, 698);
    if (event === "crack") this.#note(140, .22, 70, "square");
    if (event === "skill") this.#note(scale[this.#step++ % scale.length], .22);
    if (event === "year") this.#note(784, .3, 784);
    if (event === "over") { this.#step = 0; this.#note(294, .5, 98); }
  }

  #note(from: number, length: number, to = from, type: OscillatorType = "triangle") {
    const context = this.#context!;
    const oscillator = new OscillatorNode(context, { type, frequency: from });
    const gain = new GainNode(context, { gain: type === "square" ? .025 : .07 });
    const end = context.currentTime + length;
    oscillator.frequency.exponentialRampToValueAtTime(to, end);
    gain.gain.exponentialRampToValueAtTime(.0001, end);
    oscillator.connect(gain).connect(context.destination);
    oscillator.start();
    oscillator.stop(end);
  }
}

/* tslint:disable */
/* eslint-disable */

/**
 * A trained fold-model: the lift, the merged Gram, the solved ridge head, and the shard
 * bookkeeping that makes retraction exact.
 */
export class FoldLm {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    /**
     * The characters this model knows, as a string (the vocabulary is the corpus' alphabet).
     */
    alphabet(): string;
    /**
     * `REG-3`: the spectral cone fraction of the merged Gram.
     */
    cone_fraction(): number;
    /**
     * Design width `d`.
     */
    design_width(): number;
    /**
     * Mean negative log-likelihood (nats per token) over the held-out split.
     */
    eval_nats(): number;
    /**
     * Mean negative log-likelihood over an explicit byte range of the corpus.
     */
    eval_nats_range(from: number, to: number): number;
    /**
     * Whether the gate rejects the current prompt (a locally-computed safety decision).
     */
    gate_rejects(prompt: string): boolean;
    /**
     * The calibrated gate threshold.
     */
    gate_threshold(): number;
    /**
     * Decode from the solved head. Entirely local: no network, no server.
     */
    generate(prompt: string, max_tokens: number, temperature: number, top_k: number): string;
    /**
     * Whether a shard has been retracted.
     */
    is_retracted(shard: number): boolean;
    /**
     * The lift actually used (`0` spectral, `1` random reservoir, `2` spectral + uniform quant).
     */
    lift_kind(): number;
    /**
     * Every measured number this run produced, as a JS object.
     */
    metrics(): any;
    /**
     * Retract a shard and check the retraction against the model that never saw it.
     *
     * This is the exactness property, measured: the retracted model's held-out loss must equal
     * the control model's (a model trained with that shard excluded from the fold) to the last
     * bit the solver produces. Returns `{ ok, ms, after, never_saw, exact, control_ms }`.
     */
    retraction_exactness(shard: number): any;
    /**
     * Training rows folded.
     */
    rows_folded(): bigint;
    /**
     * The standard-comparison arm: the **same** lift and the **same** design, but the ridge head
     * is found by AdamW instead of by the Cholesky solve.
     *
     * This is the control that makes the closed-form claim checkable: the only difference
     * between the two arms is how `W` is obtained. Returns `{ valNats, ms, steps }`.
     */
    sgd_baseline(steps: number, lr: number, batch: number): any;
    /**
     * Train the pipeline over a corpus.
     *
     * `config` is a JS object; every field is optional:
     * `{ ctx, modes, codebook, nmax, lambda, stride, maxRows, shards, seed, lift }`
     * where `lift` is `0` spectral, `1` random (the `REG-4` reservoir baseline), `2` spectral
     * with a uniform quantizer.
     */
    static train(corpus: Uint8Array | number[], config: any): FoldLm;
    /**
     * The unigram baseline on the same held-out split — the floor every character model clears.
     * Computed from the training split only, so it is a baseline and not a second look at the
     * held-out data.
     */
    unigram_nats(): number;
    /**
     * Stage 4: retract a shard. Subtracts that shard's own `(G, B)` and re-solves.
     *
     * Returns the measured wall time and whether the result is bit-identical to the model that
     * never saw the shard.
     */
    unlearn(shard: number): any;
    /**
     * The held-out loss of the *current* head — after any retractions.
     */
    val_nats(): number;
}

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_foldlm_free: (a: number, b: number) => void;
    readonly foldlm_alphabet: (a: number) => [number, number];
    readonly foldlm_cone_fraction: (a: number) => number;
    readonly foldlm_design_width: (a: number) => number;
    readonly foldlm_eval_nats: (a: number) => number;
    readonly foldlm_eval_nats_range: (a: number, b: number, c: number) => number;
    readonly foldlm_gate_rejects: (a: number, b: number, c: number) => number;
    readonly foldlm_gate_threshold: (a: number) => number;
    readonly foldlm_generate: (a: number, b: number, c: number, d: number, e: number, f: number) => [number, number];
    readonly foldlm_is_retracted: (a: number, b: number) => number;
    readonly foldlm_lift_kind: (a: number) => number;
    readonly foldlm_metrics: (a: number) => any;
    readonly foldlm_retraction_exactness: (a: number, b: number) => any;
    readonly foldlm_rows_folded: (a: number) => bigint;
    readonly foldlm_sgd_baseline: (a: number, b: number, c: number, d: number) => any;
    readonly foldlm_train: (a: number, b: number, c: any) => [number, number, number];
    readonly foldlm_unigram_nats: (a: number) => number;
    readonly foldlm_unlearn: (a: number, b: number) => any;
    readonly foldlm_val_nats: (a: number) => number;
    readonly __wbindgen_exn_store: (a: number) => void;
    readonly __externref_table_alloc: () => number;
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __wbindgen_malloc: (a: number, b: number) => number;
    readonly __wbindgen_realloc: (a: number, b: number, c: number, d: number) => number;
    readonly __externref_table_dealloc: (a: number) => void;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;

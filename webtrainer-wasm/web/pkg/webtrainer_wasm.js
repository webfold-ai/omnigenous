/* @ts-self-types="./webtrainer_wasm.d.ts" */

/**
 * A trained fold-model: the lift, the merged Gram, the solved ridge head, and the shard
 * bookkeeping that makes retraction exact.
 */
export class FoldLm {
    static __wrap(ptr) {
        const obj = Object.create(FoldLm.prototype);
        obj.__wbg_ptr = ptr;
        FoldLmFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        FoldLmFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_foldlm_free(ptr, 0);
    }
    /**
     * The characters this model knows, as a string (the vocabulary is the corpus' alphabet).
     * @returns {string}
     */
    alphabet() {
        let deferred1_0;
        let deferred1_1;
        try {
            const ret = wasm.foldlm_alphabet(this.__wbg_ptr);
            deferred1_0 = ret[0];
            deferred1_1 = ret[1];
            return getStringFromWasm0(ret[0], ret[1]);
        } finally {
            wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
        }
    }
    /**
     * `REG-3`: the spectral cone fraction of the merged Gram.
     * @returns {number}
     */
    cone_fraction() {
        const ret = wasm.foldlm_cone_fraction(this.__wbg_ptr);
        return ret;
    }
    /**
     * Design width `d`.
     * @returns {number}
     */
    design_width() {
        const ret = wasm.foldlm_design_width(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * Mean negative log-likelihood (nats per token) over the held-out split.
     * @returns {number}
     */
    eval_nats() {
        const ret = wasm.foldlm_eval_nats(this.__wbg_ptr);
        return ret;
    }
    /**
     * Mean negative log-likelihood over an explicit byte range of the corpus.
     * @param {number} from
     * @param {number} to
     * @returns {number}
     */
    eval_nats_range(from, to) {
        const ret = wasm.foldlm_eval_nats_range(this.__wbg_ptr, from, to);
        return ret;
    }
    /**
     * Whether the gate rejects the current prompt (a locally-computed safety decision).
     * @param {string} prompt
     * @returns {boolean}
     */
    gate_rejects(prompt) {
        const ptr0 = passStringToWasm0(prompt, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.foldlm_gate_rejects(this.__wbg_ptr, ptr0, len0);
        return ret !== 0;
    }
    /**
     * The calibrated gate threshold.
     * @returns {number}
     */
    gate_threshold() {
        const ret = wasm.foldlm_gate_threshold(this.__wbg_ptr);
        return ret;
    }
    /**
     * Decode from the solved head. Entirely local: no network, no server.
     * @param {string} prompt
     * @param {number} max_tokens
     * @param {number} temperature
     * @param {number} top_k
     * @returns {string}
     */
    generate(prompt, max_tokens, temperature, top_k) {
        let deferred5_0;
        let deferred5_1;
        try {
            const val2 = +max_tokens;
            const val3 = +temperature;
            const val4 = +top_k;
            const ptr0 = passStringToWasm0(prompt, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len0 = WASM_VECTOR_LEN;
            const ret = wasm.foldlm_generate(this.__wbg_ptr, ptr0, len0, val2, val3, val4);
            deferred5_0 = ret[0];
            deferred5_1 = ret[1];
            return getStringFromWasm0(ret[0], ret[1]);
        } finally {
            wasm.__wbindgen_free(deferred5_0, deferred5_1, 1);
        }
    }
    /**
     * Whether a shard has been retracted.
     * @param {number} shard
     * @returns {boolean}
     */
    is_retracted(shard) {
        const ret = wasm.foldlm_is_retracted(this.__wbg_ptr, shard);
        return ret !== 0;
    }
    /**
     * The lift actually used (`0` spectral, `1` random reservoir, `2` spectral + uniform quant).
     * @returns {number}
     */
    lift_kind() {
        const ret = wasm.foldlm_lift_kind(this.__wbg_ptr);
        return ret;
    }
    /**
     * Every measured number this run produced, as a JS object.
     * @returns {any}
     */
    metrics() {
        const ret = wasm.foldlm_metrics(this.__wbg_ptr);
        return ret;
    }
    /**
     * Retract a shard and check the retraction against the model that never saw it.
     *
     * This is the exactness property, measured: the retracted model's held-out loss must equal
     * the control model's (a model trained with that shard excluded from the fold) to the last
     * bit the solver produces. Returns `{ ok, ms, after, never_saw, exact, control_ms }`.
     * @param {number} shard
     * @returns {any}
     */
    retraction_exactness(shard) {
        const ret = wasm.foldlm_retraction_exactness(this.__wbg_ptr, shard);
        return ret;
    }
    /**
     * Training rows folded.
     * @returns {bigint}
     */
    rows_folded() {
        const ret = wasm.foldlm_rows_folded(this.__wbg_ptr);
        return BigInt.asUintN(64, ret);
    }
    /**
     * The standard-comparison arm: the **same** lift and the **same** design, but the ridge head
     * is found by AdamW instead of by the Cholesky solve.
     *
     * This is the control that makes the closed-form claim checkable: the only difference
     * between the two arms is how `W` is obtained. Returns `{ valNats, ms, steps }`.
     * @param {number} steps
     * @param {number} lr
     * @param {number} batch
     * @returns {any}
     */
    sgd_baseline(steps, lr, batch) {
        const ret = wasm.foldlm_sgd_baseline(this.__wbg_ptr, steps, lr, batch);
        return ret;
    }
    /**
     * Train the pipeline over a corpus.
     *
     * `config` is a JS object; every field is optional:
     * `{ ctx, modes, codebook, nmax, lambda, stride, maxRows, shards, seed, lift }`
     * where `lift` is `0` spectral, `1` random (the `REG-4` reservoir baseline), `2` spectral
     * with a uniform quantizer.
     * @param {Uint8Array | number[]} corpus
     * @param {any} config
     * @returns {FoldLm}
     */
    static train(corpus, config) {
        const ptr0 = passArray8ToWasm0(corpus, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.foldlm_train(ptr0, len0, config);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return FoldLm.__wrap(ret[0]);
    }
    /**
     * The unigram baseline on the same held-out split — the floor every character model clears.
     * Computed from the training split only, so it is a baseline and not a second look at the
     * held-out data.
     * @returns {number}
     */
    unigram_nats() {
        const ret = wasm.foldlm_unigram_nats(this.__wbg_ptr);
        return ret;
    }
    /**
     * Stage 4: retract a shard. Subtracts that shard's own `(G, B)` and re-solves.
     *
     * Returns the measured wall time and whether the result is bit-identical to the model that
     * never saw the shard.
     * @param {number} shard
     * @returns {any}
     */
    unlearn(shard) {
        const ret = wasm.foldlm_unlearn(this.__wbg_ptr, shard);
        return ret;
    }
    /**
     * The held-out loss of the *current* head — after any retractions.
     * @returns {number}
     */
    val_nats() {
        const ret = wasm.foldlm_val_nats(this.__wbg_ptr);
        return ret;
    }
}
if (Symbol.dispose) FoldLm.prototype[Symbol.dispose] = FoldLm.prototype.free;
function __wbg_get_imports() {
    const import0 = {
        __proto__: null,
        __wbg___wbindgen_is_null_c22311b1cc228e3a: function(arg0) {
            const ret = arg0 === null;
            return ret;
        },
        __wbg___wbindgen_is_undefined_be5b34249ff1fc15: function(arg0) {
            const ret = arg0 === undefined;
            return ret;
        },
        __wbg___wbindgen_number_get_934b640d0889af78: function(arg0, arg1) {
            const obj = arg1;
            const ret = typeof(obj) === 'number' ? obj : undefined;
            getDataViewMemory0().setFloat64((arg0 >>> 0) + 8 * 1, isLikeNone(ret) ? 0 : ret, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, !isLikeNone(ret), true);
        },
        __wbg___wbindgen_throw_4c88d8bf264fd984: function(arg0, arg1) {
            throw new Error(getStringFromWasm0(arg0, arg1));
        },
        __wbg_get_2080c49015e35254: function() { return handleError(function (arg0, arg1) {
            const ret = Reflect.get(arg0, arg1);
            return ret;
        }, arguments); },
        __wbg_new_cd4348290afae586: function() {
            const ret = new Object();
            return ret;
        },
        __wbg_now_463ac581d2fc7ea3: function() {
            const ret = Date.now();
            return ret;
        },
        __wbg_set_2793479888329cb6: function() { return handleError(function (arg0, arg1, arg2) {
            const ret = Reflect.set(arg0, arg1, arg2);
            return ret;
        }, arguments); },
        __wbindgen_generic_0000000000000001: function(arg0) {
            // Cast intrinsic for `F64 -> Externref`.
            const ret = arg0;
            return ret;
        },
        __wbindgen_generic_0000000000000002: function(arg0, arg1) {
            // Cast intrinsic for `Ref(String) -> Externref`.
            const ret = getStringFromWasm0(arg0, arg1);
            return ret;
        },
        __wbindgen_init_externref_table: function() {
            const table = wasm.__wbindgen_externrefs;
            table.set(0, undefined);
            table.set(1024, undefined);
            table.set(1025, null);
            table.set(1026, true);
            table.set(1027, false);
        },
    };
    return {
        __proto__: null,
        "./webtrainer_wasm_bg.js": import0,
    };
}

const FoldLmFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_foldlm_free(ptr, 1));

function addToExternrefTable0(obj) {
    const idx = wasm.__externref_table_alloc();
    wasm.__wbindgen_externrefs.set(idx, obj);
    return idx;
}

let cachedDataViewMemory0 = null;
function getDataViewMemory0() {
    if (cachedDataViewMemory0 === null || cachedDataViewMemory0.buffer.detached === true || (cachedDataViewMemory0.buffer.detached === undefined && cachedDataViewMemory0.buffer !== wasm.memory.buffer)) {
        cachedDataViewMemory0 = new DataView(wasm.memory.buffer);
    }
    return cachedDataViewMemory0;
}

function getStringFromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return decodeText(getUint8ArrayMemory0().subarray(ptr, ptr + len));
}

let cachedUint8ArrayMemory0 = null;
function getUint8ArrayMemory0() {
    if (cachedUint8ArrayMemory0 === null || cachedUint8ArrayMemory0.byteLength === 0) {
        cachedUint8ArrayMemory0 = new Uint8Array(wasm.memory.buffer);
    }
    return cachedUint8ArrayMemory0;
}

function handleError(f, args) {
    try {
        return f.apply(this, args);
    } catch (e) {
        const idx = addToExternrefTable0(e);
        wasm.__wbindgen_exn_store(idx);
    }
}

function isLikeNone(x) {
    return x === undefined || x === null;
}

function passArray8ToWasm0(arg, malloc) {
    const ptr = malloc(arg.length * 1, 1) >>> 0;
    getUint8ArrayMemory0().set(arg, ptr / 1);
    WASM_VECTOR_LEN = arg.length;
    return ptr;
}

function passStringToWasm0(arg, malloc, realloc) {
    if (realloc === undefined) {
        const buf = cachedTextEncoder.encode(arg);
        const ptr = malloc(buf.length, 1) >>> 0;
        getUint8ArrayMemory0().subarray(ptr, ptr + buf.length).set(buf);
        WASM_VECTOR_LEN = buf.length;
        return ptr;
    }

    let len = arg.length;
    let ptr = malloc(len, 1) >>> 0;

    const mem = getUint8ArrayMemory0();

    let offset = 0;

    for (; offset < len; offset++) {
        const code = arg.charCodeAt(offset);
        if (code > 0x7F) break;
        mem[ptr + offset] = code;
    }
    if (offset !== len) {
        if (offset !== 0) {
            arg = arg.slice(offset);
        }
        ptr = realloc(ptr, len, len = offset + arg.length * 3, 1) >>> 0;
        const view = getUint8ArrayMemory0().subarray(ptr + offset, ptr + len);
        const ret = cachedTextEncoder.encodeInto(arg, view);

        offset += ret.written;
        ptr = realloc(ptr, len, offset, 1) >>> 0;
    }

    WASM_VECTOR_LEN = offset;
    return ptr;
}

function takeFromExternrefTable0(idx) {
    const value = wasm.__wbindgen_externrefs.get(idx);
    wasm.__externref_table_dealloc(idx);
    return value;
}

let cachedTextDecoder = new TextDecoder('utf-8', { ignoreBOM: true });
cachedTextDecoder.decode();
const MAX_SAFARI_DECODE_BYTES = 2146435072;
let numBytesDecoded = 0;
function decodeText(bytes) {
    numBytesDecoded += bytes.length;
    if (numBytesDecoded >= MAX_SAFARI_DECODE_BYTES) {
        cachedTextDecoder = new TextDecoder('utf-8', { ignoreBOM: true });
        cachedTextDecoder.decode();
        numBytesDecoded = bytes.length;
    }
    return cachedTextDecoder.decode(bytes);
}

const cachedTextEncoder = new TextEncoder();

if (!('encodeInto' in cachedTextEncoder)) {
    cachedTextEncoder.encodeInto = function (arg, view) {
        const buf = cachedTextEncoder.encode(arg);
        view.set(buf);
        return {
            read: arg.length,
            written: buf.length
        };
    };
}

let WASM_VECTOR_LEN = 0;

let wasmModule, wasmInstance, wasm;
function __wbg_finalize_init(instance, module) {
    wasmInstance = instance;
    wasm = instance.exports;
    wasmModule = module;
    cachedDataViewMemory0 = null;
    cachedUint8ArrayMemory0 = null;
    wasm.__wbindgen_start();
    return wasm;
}

async function __wbg_load(module, imports) {
    if (typeof Response === 'function' && module instanceof Response) {
        if (!module.ok) {
            throw new Error(`failed to fetch Wasm: ${module.status} ${module.statusText} fetching '${module.url}'`);
        }

        if (typeof WebAssembly.instantiateStreaming === 'function') {
            try {
                return await WebAssembly.instantiateStreaming(module, imports);
            } catch (e) {
                const validResponse = expectedResponseType(module.type);

                if (validResponse && module.headers.get('Content-Type') !== 'application/wasm') {
                    console.warn("`WebAssembly.instantiateStreaming` failed because your server does not serve Wasm with `application/wasm` MIME type. Falling back to `WebAssembly.instantiate` which is slower. Original error:\n", e);

                } else { throw e; }
            }
        }

        const bytes = await module.arrayBuffer();
        return await WebAssembly.instantiate(bytes, imports);
    } else {
        const instance = await WebAssembly.instantiate(module, imports);

        if (instance instanceof WebAssembly.Instance) {
            return { instance, module };
        } else {
            return instance;
        }
    }

    function expectedResponseType(type) {
        switch (type) {
            case 'basic': case 'cors': case 'default': return true;
        }
        return false;
    }
}

function initSync(module) {
    if (wasm !== undefined) return wasm;


    if (module !== undefined) {
        if (Object.getPrototypeOf(module) === Object.prototype) {
            ({module} = module)
        } else {
            console.warn('using deprecated parameters for `initSync()`; pass a single object instead')
        }
    }

    const imports = __wbg_get_imports();
    if (!(module instanceof WebAssembly.Module)) {
        module = new WebAssembly.Module(module);
    }
    const instance = new WebAssembly.Instance(module, imports);
    return __wbg_finalize_init(instance, module);
}

let __wbg_init_promise;
async function __wbg_init(module_or_path) {
    if (wasm !== undefined) return wasm;
    if (__wbg_init_promise === undefined) {
        __wbg_init_promise = __wbg_init_once(module_or_path);
        __wbg_init_promise.catch(() => { __wbg_init_promise = undefined; });
    }
    return __wbg_init_promise;
}

async function __wbg_init_once(module_or_path) {

    if (module_or_path !== undefined) {
        if (Object.getPrototypeOf(module_or_path) === Object.prototype) {
            ({module_or_path} = module_or_path)
        } else {
            console.warn('using deprecated parameters for the initialization function; pass a single object instead')
        }
    }

    if (module_or_path === undefined) {
        module_or_path = new URL('webtrainer_wasm_bg.wasm', import.meta.url);
    }
    const imports = __wbg_get_imports();

    if (typeof module_or_path === 'string' || (typeof Request === 'function' && module_or_path instanceof Request) || (typeof URL === 'function' && module_or_path instanceof URL)) {
        module_or_path = fetch(module_or_path);
    }

    const { instance, module } = await __wbg_load(await module_or_path, imports);

    return __wbg_finalize_init(instance, module);
}

export { initSync, __wbg_init as default };

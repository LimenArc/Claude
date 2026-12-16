package dev.gpt2interp

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/** Qwen3.5 publishes its language model under text_config; the app must read it from there. */
class Qwen35ConfigTest {
    private val types = (0 until 24).joinToString(",") { if (it % 4 == 3) "\"full_attention\"" else "\"linear_attention\"" }
    // Qwen/Qwen3.5-2B config.json (vision fields trimmed)
    private val config = JSONObject("""
        {"architectures":["Qwen3_5ForConditionalGeneration"],"image_token_id":248056,"model_type":"qwen3_5",
         "text_config":{"attn_output_gate":true,"eos_token_id":248044,"full_attention_interval":4,"head_dim":256,"hidden_size":2048,
          "intermediate_size":6144,"layer_types":[$types],"linear_conv_kernel_dim":4,"linear_key_head_dim":128,"linear_num_key_heads":16,
          "linear_num_value_heads":16,"linear_value_head_dim":128,"max_position_embeddings":262144,"num_attention_heads":8,
          "num_hidden_layers":24,"num_key_value_heads":2,"rms_norm_eps":1e-06,"tie_word_embeddings":true,"vocab_size":248320,
          "rope_parameters":{"mrope_interleaved":true,"mrope_section":[11,11,10],"rope_type":"default","rope_theta":10000000,"partial_rotary_factor":0.25}},
         "tie_word_embeddings":true,"vision_config":{"depth":24,"hidden_size":1024,"out_hidden_size":2048}}
    """.trimIndent())

    @Test
    fun readsTextConfig() {
        val e = ModelEntry.fromConfig("Qwen--Qwen3.5-2B", "Qwen/Qwen3.5-2B", "Qwen3.5-2B", listOf("model.safetensors"), 2_274_069_824L,
            "BF16", config, "chatml", true, "tokenizer.json", listOf(248046))
        assertTrue(e.arch in SUPPORTED_ARCHS)   // the Qwen3.5 9B option runs in Fold Lab v8 too
        assertTrue(e.hybrid)
        assertEquals(24, e.layers); assertEquals(6, e.attnLayers)
        assertEquals(2048, e.hidden); assertEquals(6144, e.inter); assertEquals(8, e.heads); assertEquals(2, e.kvHeads)
        assertEquals(256, e.headDim); assertEquals(248320, e.vocab); assertEquals(262144, e.maxCtx)
        assertEquals(1e7f, e.cfg[0], 1f); assertEquals(1e-6f, e.cfg[1], 1e-9f); assertEquals(0f, e.cfg[2])
        assertEquals(8f, e.cfg[7]); assertEquals(256f, e.cfg[8]); assertEquals(0.25f, e.cfg[9]); assertEquals(128f, e.cfg[10])
        assertTrue(248044 in e.eos && 248046 in e.eos)
        // round trip through meta.json
        val back = ModelEntry.fromJson(e.toJson())
        assertEquals(6, back.attnLayers); assertTrue(back.cfg.contentEquals(e.cfg))
        // only the 6 attention layers hold a KV cache: 32k context costs 2*6*32768*2*256*4 bytes
        assertEquals(2L * 6 * 32768 * 2 * 256 * 4, e.need(32768).kv)
    }

    @Test
    fun olderModelsUnchanged() {
        val q3 = JSONObject("""{"architectures":["Qwen3ForCausalLM"],"num_attention_heads":16,"hidden_size":2048,"head_dim":128,
            "rope_theta":1000000,"rms_norm_eps":1e-6,"num_hidden_layers":28,"intermediate_size":6144,"num_key_value_heads":8,
            "vocab_size":151936,"max_position_embeddings":40960,"eos_token_id":151645}""")
        val e = ModelEntry.fromConfig("q3", "Qwen/Qwen3-1.7B", "Qwen3", listOf("a"), 2_031_739_904L, "BF16", q3, "chatml", true, "tokenizer.json", emptyList())
        assertTrue(!e.hybrid); assertEquals(28, e.attnLayers); assertEquals(1e6f, e.cfg[0], 1f); assertEquals(1f, e.cfg[9])
        // an entry saved by v8 (no attnLayers field) still loads with every layer cached
        val o = e.toJson().apply { remove("attnLayers") }
        assertEquals(28, ModelEntry.fromJson(o).attnLayers)
    }
}

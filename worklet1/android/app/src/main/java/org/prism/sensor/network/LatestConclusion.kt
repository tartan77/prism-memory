package org.prism.sensor.network

import org.json.JSONObject

data class FactorState(val state: String, val status: String, val confidence: Double?)

data class InferenceItem(val label: String, val description: String, val confidence: Double?)

/** A hub guess about what might help next; always shown to the user as a suggestion, never as fact. */
data class SuggestionItem(val kind: String, val text: String, val confidence: Double?)

/** The hub's newest processed 30 s window, as served by GET /sessions/{id}/latest. */
data class LatestConclusion(
    val windowStart: String,
    val windowEnd: String,
    val reasoningStatus: String,
    val summary: String,
    val inferences: List<InferenceItem>,
    val factors: Map<String, FactorState>,
    val processedAt: String,
    val pendingWindows: Int,
    val suggestions: List<SuggestionItem> = emptyList(),
) {
    companion object {
        fun fromJson(obj: JSONObject): LatestConclusion {
            val inferences = obj.optJSONArray("inferences")?.let { arr ->
                (0 until arr.length()).mapNotNull { i ->
                    arr.optJSONObject(i)?.let {
                        InferenceItem(it.optString("label"), it.optString("description"), it.optDoubleOrNull("confidence"))
                    }
                }
            }.orEmpty()
            val factors = linkedMapOf<String, FactorState>()
            obj.optJSONObject("factors")?.let { f ->
                f.keys().forEach { name ->
                    f.optJSONObject(name)?.let {
                        factors[name] = FactorState(
                            state = it.optStringOrEmpty("state"),
                            status = it.optStringOrEmpty("status"),
                            confidence = it.optDoubleOrNull("confidence"),
                        )
                    }
                }
            }
            val suggestions = obj.optJSONArray("suggestions")?.let { arr ->
                (0 until arr.length()).mapNotNull { i ->
                    arr.optJSONObject(i)?.let {
                        val text = it.optStringOrEmpty("text")
                        if (text.isBlank()) null
                        else SuggestionItem(it.optStringOrEmpty("kind"), text, it.optDoubleOrNull("confidence"))
                    }
                }
            }.orEmpty()
            return LatestConclusion(
                windowStart = obj.optString("window_start"),
                windowEnd = obj.optString("window_end"),
                reasoningStatus = obj.optString("reasoning_status", "not_completed"),
                summary = obj.optString("summary"),
                inferences = inferences,
                factors = factors,
                processedAt = obj.optString("processed_at"),
                pendingWindows = obj.optInt("pending_windows", 0),
                suggestions = suggestions,
            )
        }

        private fun JSONObject.optDoubleOrNull(key: String): Double? =
            if (isNull(key)) null else optDouble(key).takeUnless { it.isNaN() }

        private fun JSONObject.optStringOrEmpty(key: String): String = if (isNull(key)) "" else optString(key)
    }
}

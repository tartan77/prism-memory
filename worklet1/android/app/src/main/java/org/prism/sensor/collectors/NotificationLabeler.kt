package org.prism.sensor.collectors

/** On-device keyword/category classifier. Its output is the only thing derived from the text that is uploaded. */
object NotificationLabeler {
    private val PROMO = Regex("""\b(sale|offers?|discounts?|deals?|coupons?|cashback|promo)\b|% off\b""", RegexOption.IGNORE_CASE)
    private val REMINDER = Regex("""\b(remind\w*|due|meeting)\b""", RegexOption.IGNORE_CASE)

    fun label(title: String, text: String, category: String?): String {
        val content = "$title\n$text"
        return when {
            category == "msg" -> "message"
            PROMO.containsMatchIn(content) -> "promo"
            REMINDER.containsMatchIn(content) -> "reminder"
            else -> "other"
        }
    }
}

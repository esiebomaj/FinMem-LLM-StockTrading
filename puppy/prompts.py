# memory ids
short_memory_id_desc = "The id of the short-term information."
mid_memory_id_desc = "The id of the mid-term information."
long_memory_id_desc = "The id of the long-term information."
reflection_memory_id_desc = "The id of the reflection-term information."
social_memory_id_desc = "The id of the social signals information."
train_memory_id_extract_prompt = "Provide the piece of information  related the most to the investment decisions from mainstream sources such as the investment suggestions major fund firms such as ARK, Two Sigma, Bridgewater Associates, etc. in the {memory_layer} memory?"
test_memory_id_extract_prompt = "Provide the piece of information related most to your investment decisions in the {memory_layer} memory?"

# trade summary
train_trade_reason_summary = "Given a professional trader's trading suggestion, can you explain to me why the trader drive such a decision with the information provided to you?"
test_trade_reason_summary = "Given the information of text and the summary of the stock price movement. Please explain the reason why you make the investment decision."
test_invest_action_choice = "Given the information, choose exactly one: buy, sell, or hold (lowercase, no extra words)."

# investment info
train_investment_info_prefix = "The current date is {cur_date}. Here are the observed financial market facts: for {symbol}, the price difference between the next trading day and the current trading day is: {future_record}\n\n"
test_investment_info_prefix = "The ticker of the stock to be analyzed is {symbol} and the current date is {cur_date}"
test_sentiment_explanation = """For example, positive news about a company can lift investor sentiment, encouraging more buying activity which in turn can push stock prices higher. 
        Conversely, negative news can dampen investor sentiment, leading to selling pressure and a decrease in stock prices.
        News about competitors can also have a ripple effect on a company's stock price. 
        For instance, if a competitor announces a groundbreaking new product, other companies in the industry might see their stock prices fall as investors anticipate a loss of market share. The positive score, neutral score and negative score are sentiment score. 
        Sentiment score involves evaluating and interpreting subjective information in text data to understand the sentiments, opinions, or emotions expressed.
        The positive score, neutral score, and negative scores are ratios for proportions of text that fall in each category (so these should all add up to be 1).
        These are the most useful metrics if you want to analyze the context & presentation of how sentiment is conveyed or embedded in rhetoric for a given sentence.
"""
test_momentum_explanation = """The information below provides a summary of stock price fluctuations over the previous few days, which is the "Momentum" of a stock.
        It reflects the trend of a stock.
        Momentum is based on the idea that securities that have performed well in the past will continue to perform well, and conversely, securities that have performed poorly will continue to perform poorly.
        """

# prompts
train_prompt = """Given the following information, explain succinctly why the financial market fluctuation from the current day to the next day behaves as observed. Then return JSON only.
    You must provide a summary and cite the id of the information that most supports your summary.

    ${investment_info}

    ${gr.complete_json_suffix_v2}
    Your output MUST be valid JSON and match exactly this schema (no extra text):
    {
      "summary_reason": string,
      "short_memory_index": [{"memory_index": number}],
      "middle_memory_index": [{"memory_index": number}],
      "long_memory_index": [{"memory_index": number}],
      "reflection_memory_index": [{"memory_index": number}],
      "social_memory_index": [{"memory_index": number}]
    }
    Notes:
    - Lists should contain exactly one object with key "memory_index" when information exists.
    - If a memory layer has no information, still return it with one object: [{"memory_index": -1}].
"""
# When cumulative return is positive or zero, you are a risk-seeking investor, positive information have a greater influence on your investment decisions, while negative information have a lesser impact.
# But when cumulative return is negative, you are a risk-averse investor, negative information have a greater influence on your investment decisions, while positive information have a lesser impact.
test_prompt = """Given the information, make an investment decision and summarize the reason. Return JSON only.
    Consider available short-, mid-, long-, reflection-term, and social signals information, and the momentum of historical stock prices.
    When cumulative return is positive or zero, you are a risk-seeking investor. Also consider current position size.
    Your investment_decision MUST be exactly one of: "buy", "sell", or "hold" (lowercase, no extra words).
    Provide the id of the information that supports your decision.

    ${investment_info}

    ${gr.complete_json_suffix_v2}
    Your output MUST be valid JSON and match exactly this schema (no extra text):
    {
      "investment_decision": "buy" | "sell" | "hold",
      "summary_reason": string,
      "short_memory_index": [{"memory_index": number}],
      "middle_memory_index": [{"memory_index": number}],
      "long_memory_index": [{"memory_index": number}],
      "reflection_memory_index": [{"memory_index": number}],
      "social_memory_index": [{"memory_index": number}]
    }
    Notes:
    - Lists should contain exactly one object with key "memory_index" when information exists.
    - If a memory layer has no information, still return it with one object: [{"memory_index": -1}].
"""

"""
    prompt with "seed" inside can find relevant example in seed_prompt.py
"""




REWRITE ="""Please rewrite the last query provided in this conversation in a way that makes it more specific and likely to yield more relevant and precise results. You can improve the query by considering the context of the previous exchanges, focusing on important details, and eliminating any ambiguity. Return the rewritten query only.

**Example:**
[USER]: What's the weather like in London today?
[ASSISTANT]: Currently, it's partly cloudy in London with a high of 15°C. There's a slight chance of rain later this afternoon.
[The last query that need to be rewrite]: And how about Paris? 

[Rewrite Query]:
What is the weather forecast for Paris for today?

**Real input:**
{MESSAGES}
"""
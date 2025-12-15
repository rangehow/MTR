"""
    prompt with "seed" inside can find relevant example in seed_prompt.py
"""

QUERY_WO_HISTORY="""You will be given multiple reference documents, each begins with [Document ID]. 
Generate ONE natural-sounding question that:
1. Can be directly answered by ONLY ONE specific document
2. Sounds like a human question (don't mention the document)
3. Starts with the corresponding [Document ID]


Format: [Document ID] Your question here

Here is an example:

{SEED}

Here is the real user input:

**Documents:**
{DOCUMENTS}

"""



RESPONSE="""Based on the provided documents (and considering previous conversation, if applicable), think step-by-step and provide a detailed and complete answer to the user's question. Do not mention any document names or source information in your response.

**Documents:**
{DOCUMENTS}

**Question:**
{QUESTION}
"""



QUERY_W_HISTORY="""You will be given a conversation history and multiple reference documents, each beginning with [Document ID].

Generate one natural-sounding question that:
1. Can be directly answered by ONLY ONE specific document (don't mention the document).
2. Is not similar to previous questions in the conversation history.
3. Starts with the corresponding [Document ID].

Format: [Document ID] Your question here

Here is an example:

{SEED}

Here is the real user input:

**Conversation History:**
{HISTORY}

**Documents:**
{DOCUMENTS}

"""



PHRASE ="""You are an expert in natural language processing and conversational AI. Your task is to analyze the provided dialogue and rewrite the last user query into a version that sounds highly natural and conversational, as if it were part of a casual chat or small talk between humans.

**Core Guiding Principle: Brevity and Naturalness**
Your primary goal is to achieve naturalness through conciseness. If the original query is already conversational and easily understood from the context, your main task is to **compress it as much as possible** without sacrificing clarity or naturalness, rather than performing a complex rewrite. If the original query is already perfectly concise and natural, you can return it as is.

**Specific Requirements for the Rewritten Query:**

1.  **Naturalness:** It should flow smoothly and sound like spontaneous human speech.
2.  **Incorporate Conversational Features:**
    *   **Coreference:** Use pronouns (e.g., "it," "they," "that one") or other referring expressions where appropriate, leveraging the context from the preceding dialogue turns.
    *   **Ellipsis:** Omit words or phrases that are easily understood from the context (e.g., "What about Paris?" instead of "What is the weather forecast for Paris?").
    *   Use common conversational fillers or phrasings if appropriate (e.g., "How about...", "And...", "So,...").
3.  **Meaning Preservation:** This is CRUCIAL. The rewritten query MUST retain the exact original intent and meaning of the original query. Do not add new information, change the core question, or introduce ambiguity that wasn't there. Ensure the rewritten query seeks the same information or performs the same function as the original.
4.  **Principle of Compression:** Prioritize conciseness. If the context of the dialogue makes the original query's intent absolutely clear, the rewritten query should be as short as possible. The goal is to create the most compressed version that a human would naturally use in that specific conversational moment.

**Example:**
[USER]: What's the weather like in London today?
[ASSISTANT]: Currently, it's partly cloudy in London with a high of 15°C. There's a slight chance of rain later this afternoon.
[The last query that need to be rewrite]: What is the weather forecast for Paris for today?

[Rewrite Query]:
And how about Paris?

**Real input:**
{MESSAGES}
"""
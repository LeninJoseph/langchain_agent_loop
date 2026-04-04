import ollama


from dotenv import load_dotenv
from langsmith import traceable

load_dotenv()


MAX_ITERATIONS = 10
MODEL = "qwen3.5"


@traceable(run_type="tool")
def get_product_price(product: str) -> float:
    """ Look up the price of a product in the Catalogue."""

    print(f"Looking up price for {product}...")
    prices = {'laptop': 999.99, 'phone': 499.99, 'tablet': 299.99}
    return prices.get(product, 0)


@traceable(run_type="tool")
def apply_discount(price: float, discount_tier: str) -> float:
    """ Apply a discount to a price."""

    print(f"Applying {discount_tier}% discount to {price}...")
    discount_percentage = {"bronze": 5, "silver": 10,
                           "gold": 15}.get(discount_tier, 0)
    return round(price * (1 - discount_percentage / 100), 2)

# Difference 2: without @tool we must MANUALLY define the JSON schema for each function
# This is exactly what longchain's @tool decorator generates automatically.
# from the functions, type hints and dock string


tools_for_llm = [
    {
        "type": "function",
        "function": {
            "name": "get_product_price",
            "description": "Look up the price of a product in the Catalogue.",
            "parameters": {
                "type": "object",
                "properties": {
                    "product": {
                        "type": "string",
                        "description": "The name of the product to look up."
                    }
                },
                "required": ["product"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "apply_discount",
            "description": "Apply a discount to a price.",
            "parameters": {
                "type": "object",
                "properties": {
                    "price": {
                        "type": "number",
                        "description": "The original price before discount."
                    },
                    "discount_tier": {
                        "type": "string",
                        "description": "The discount tier to apply (bronze, silver, gold)."
                    }
                },
                "required": ["price", "discount_tier"]
            }
        }
    }
]


@traceable(name="Ollama Chat", run_type="llm")
def ollama_chat_traced(message):
    return ollama.chat(model=MODEL, messages=message, tools=tools_for_llm)

# Agent loop


@traceable(name="Ollama Agent Loop")
def run_agent(question: str):
    tools_dict = {"get_product_price": get_product_price,
                  "apply_discount": apply_discount}

    print(f"Question: {question}")
    print("=" * 50)

    messages = [{
        "role": "system",
        "content": (
            "You are a helpful shopping assistant. "
                "You have access to a product catalog tool "
                "and a discount tool.\n\n"
                "STRICT RULES — you must follow these exactly:\n"
                "1. NEVER guess or assume any product price. "
                "You MUST call get_product_price first to get the real price.\n"
                "2. Only call apply_discount AFTER you have received "
                "a price from get_product_price. Pass the exact price "
                "returned by get_product_price — do NOT pass a made-up number.\n"
                "3. NEVER calculate discounts yourself using math. "
                "Always use the apply_discount tool.\n"
                "4. If the user does not specify a discount tier, "
                "ask them which tier to use — do NOT assume one."
        )
    }, {
        "role": "user",
        "content": question
    }]

    for i in range(1, MAX_ITERATIONS + 1):
        print(f"Iteration {i}")
        resposnse = ollama_chat_traced(message=messages)

        ai_message = resposnse.message
        # print(f"AI: {ai_message}")

        tool_calls = ai_message.tool_calls

        if not tool_calls:
            print("No tool calls, final answer:")
            print(ai_message.content)
            return ai_message.content

        tool_call = tool_calls[0]
        tool_name = tool_call.function.name
        tool_args = tool_call.function.arguments

        print(f"Calling tool: {tool_name} with args: {tool_args}")

        tool_to_use = tools_dict.get(tool_name)
        if tool_to_use is None:
            print(f"Tool {tool_name} not found.")
            raise ValueError(f"Tool {tool_name} not found.")

        observation = tool_to_use(**tool_args)
        print(f"Observation: {observation}")

        messages.append(ai_message)
        messages.append({
            "role": "tool",
            "content": str(observation)
        })

    return None


if __name__ == "__main__":
    question = "What is the price of a laptop and what is the discounted price after applying a gold discount?"
    result = run_agent(question)
    print(f"Final result: {result}")

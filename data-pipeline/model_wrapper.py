from abc import ABC, abstractmethod
import json
from openai import OpenAI
# from langchain_together import Together
from tenacity import retry, stop_after_attempt, wait_fixed

MAX_ATTEMPTS = 5
WAIT_TIME = 10

class Model_Wrapper(ABC):
    @retry(stop=stop_after_attempt(MAX_ATTEMPTS), wait=wait_fixed(WAIT_TIME))
    def summarize(self, text, summary_token_size = 200):
        return self._summarize(text, summary_token_size)
    
    @abstractmethod
    def _summarize(self, text, summary_token_size):
        pass

    @abstractmethod
    def _sentiment(self, text):
        pass
    
class Chatgpt(Model_Wrapper):
    def __init__(self, key, model_name):
        self.client = OpenAI(api_key=key)
        self.model_name = model_name

    def _summarize(self, text, summary_token_size):
        # Optional: truncate very long inputs
        if len(text) > 12000:
            text = text[:12000]

        prompt = f"Summarize the following news within {summary_token_size} tokens:\n\n{text}\n\nSummary:"
        resp = self.client.chat.completions.create(
            model=self.model_name,                   # e.g., "gpt-3.5-turbo-0125" or "gpt-4o-mini"
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt},
            ],
            max_tokens=summary_token_size,
            temperature=0.2,
        )
        content = (resp.choices[0].message.content or "").strip()
        return content
    
    def _sentiment(self, text, ticker):
        prompt = (
            "You are a precise sentiment classifier. "
            "Return a JSON object only. "
            "Classify the sentiment of the text as -1 (negative), 0 (neutral), or 1 (positive). "
            'Respond in JSON of the form {"label": -1|0|1}.'
        )
        resp = self.client.chat.completions.create(
            model=self.model_name,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": "You are a precise sentiment classifier that outputs JSON only."},
                {"role": "user", "content": prompt + "\n\nText:\n" + text},
            ],
            temperature=0,
            max_tokens=10,
        )
        content = resp.choices[0].message.content.strip()
        sentiment = float(json.loads(content)["label"])
        print("sentiment", sentiment)
        return sentiment
    
class Dummy(Model_Wrapper):
    '''
    For test only
    '''
    import random
    import time
    def __init__(self, *args, **kwargs) -> None:
        print("Initializing a dummy model!")
    
    def _summarize(self, text, summary_token_size):
        self.time.sleep(self.random.randint(1, 5))
        if self.random.random() < 0.1:
            print("attempt", summary_token_size)
            raise
        else:
            return text[:summary_token_size]
    
    def _sentiment(self, text, ticker):
        return 0
    
class Model_Factory:
    registered_model_class = ("chatgpt", 'together', 'dummy')
    @classmethod
    def create_model(cls, model_class:str, key:str = None, model_name:str = None, *args, **kwargs)->(Chatgpt):
        assert model_class in cls.registered_model_class, f"Invalid model class name: choose one from {cls.registered_model_class}"
        match model_class:
            case "chatgpt":
                return Chatgpt(key, model_name)
            # case "together":
            #     return Together(key, model_name)
            case "dummy":
                return Dummy()
            case _:
                raise

    

    
    
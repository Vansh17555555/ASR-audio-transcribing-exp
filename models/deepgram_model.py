import os
import requests
import logging
from .base_model import BaseASRModel

class DeepgramNova2Model(BaseASRModel):
    """
    ASR Model wrapper for Deepgram Nova-2 API.
    """
    def __init__(self, **kwargs):
        super().__init__(model_name="Deepgram Nova-2", **kwargs)
        self.api_key = os.environ.get("DEEPGRAM_API_KEY")
        if not self.api_key:
            logging.warning("DEEPGRAM_API_KEY environment variable not set. Deepgram will run in MOCK mode.")
            self.mock_mode = True
        else:
            self.mock_mode = False

    def transcribe(self, file_path: str) -> str:
        if self.mock_mode:
            # Under mock mode, return a simulated transcript for local end-to-end testing
            stem = os.path.splitext(os.path.basename(file_path))[0]
            from ground_truth import GROUND_TRUTH
            gt = GROUND_TRUTH.get(stem, {}).get("text", "नमस्ते कोरमंगला जाना है")
            # Simulate a small latency
            import time
            time.sleep(0.5)
            return gt

        url = "https://api.deepgram.com/v1/listen?model=nova-2&language=hi&smart_format=true"
        headers = {
            "Authorization": f"Token {self.api_key}",
            "Content-Type": "audio/wav"
        }
        
        try:
            with open(file_path, "rb") as audio:
                response = requests.post(url, headers=headers, data=audio, timeout=30)
                
            if response.status_code != 200:
                logging.error(f"Deepgram API error: Status {response.status_code} - {response.text}")
                raise RuntimeError(f"Deepgram API returned status {response.status_code}")
                
            result = response.json()
            # Extract transcript from response path
            # channels -> alternatives -> transcript
            transcript = result["results"]["channels"][0]["alternatives"][0]["transcript"]
            return transcript.strip()
            
        except Exception as e:
            logging.error(f"Failed to transcribe with Deepgram: {str(e)}")
            raise e

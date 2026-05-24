import os
# Configure Hugging Face to use the V: drive cache and disable false Windows warning checks
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HF_HUB_DISABLE_DISK_SPACE_WARNING"] = "1"
os.environ["HF_HOME"] = "V:\\.cache\\huggingface"

import time
import logging
from .base_model import BaseASRModel

class IndicWav2VecModel(BaseASRModel):
    """
    ASR Model wrapper for AI4Bharat indicwav2vec_v1_hindi HuggingFace model.
    Wav2Vec2 CTC-based local model requiring 16kHz resampled audio.
    """
    def __init__(self, use_mock=False, **kwargs):
        super().__init__(model_name="AI4Bharat IndicWav2Vec Hindi", **kwargs)
        self.use_mock = use_mock
        self.processor = None
        self.model = None
        self.device = None
        self.load_failed = False

    def load_model(self):
        if self.load_failed:
            raise RuntimeError("IndicWav2Vec model loading previously failed. Skipping initialization.")
        if self.model is not None or self.use_mock:
            return
        
        logging.info("Loading local AI4Bharat 'indicwav2vec_v1_hindi' model from Hugging Face...")
        try:
            import torch
            from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
        except ImportError as e:
            self.load_failed = True
            logging.error("Failed to import torch or transformers. Please make sure they are installed.")
            raise e

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logging.info(f"IndicWav2Vec loaded onto device: {self.device.upper()}")
        
        model_id = "Harveenchadha/vakyansh-wav2vec2-hindi-him-4200"
        try:
            self.processor = Wav2Vec2Processor.from_pretrained(model_id)
            try:
                self.model = Wav2Vec2ForCTC.from_pretrained(model_id).to(self.device)
            except Exception as cuda_err:
                if self.device == "cuda":
                    logging.warning(f"Failed to load IndicWav2Vec on CUDA: {cuda_err}. Falling back to CPU...")
                    import torch
                    torch.cuda.empty_cache()
                    self.device = "cpu"
                    self.model = Wav2Vec2ForCTC.from_pretrained(model_id).to("cpu")
                else:
                    raise cuda_err
            self.model.eval()  # set model to evaluation mode
            logging.info("IndicWav2Vec model loaded successfully.")
        except Exception as e:
            self.load_failed = True
            logging.error(f"Failed to load IndicWav2Vec model weights from Hugging Face: {e}")
            raise e

    def transcribe(self, file_path: str) -> str:
        if self.load_failed:
            raise RuntimeError("IndicWav2Vec model loading/transcription previously failed. Skipping.")

        if self.use_mock:
            # Under mock mode, simulate wav2vec CTC transcription:
            # Typical lack of punctuation, minor phonetic spelling differences, fast CTC runtime
            stem = os.path.splitext(os.path.basename(file_path))[0]
            from ground_truth import GROUND_TRUTH
            gt = GROUND_TRUTH.get(stem, {}).get("text", "")
            time.sleep(0.15)  # Wav2Vec2 CTC is highly parallel and extremely fast
            
            # Simulate phonetic errors typical in CTC models
            simulated = gt
            if "मेट्रो" in simulated:
                simulated = simulated.replace("मेट्रो", "मेटरो")
            if "स्टेशन" in simulated:
                simulated = simulated.replace("स्टेशन", "टेसन")
            if "व्हाइटफील्ड" in simulated:
                simulated = simulated.replace("व्हाइटफील्ड", "वाइटफील्ड")
            return simulated

        self.load_model()
        import torch
        import librosa
        
        try:
            # Wav2Vec2 requires exactly 16000Hz sampling rate
            speech, sr = librosa.load(file_path, sr=16000)
            
            # Preprocess the audio input
            inputs = self.processor(speech, sampling_rate=16000, return_tensors="pt")
            
            try:
                input_values = inputs.input_values.to(self.device)
                # Forward pass through CTC model (no gradients needed)
                with torch.no_grad():
                    logits = self.model(input_values).logits
            except Exception as run_err:
                if self.device == "cuda":
                    logging.warning(f"IndicWav2Vec forward pass failed on CUDA: {run_err}. Retrying on CPU...")
                    import torch
                    torch.cuda.empty_cache()
                    self.device = "cpu"
                    self.model = self.model.to("cpu")
                    input_values = inputs.input_values.to("cpu")
                    with torch.no_grad():
                        logits = self.model(input_values).logits
                else:
                    raise run_err
            
            # Retrieve predicted token IDs and decode them
            predicted_ids = torch.argmax(logits, dim=-1)
            transcription = self.processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
            return transcription.strip()
            
        except Exception as e:
            self.load_failed = True
            logging.error(f"Failed to transcribe with IndicWav2Vec: {str(e)}")
            raise e

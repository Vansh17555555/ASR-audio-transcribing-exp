import os
import time
import logging
from .base_model import BaseASRModel

class WhisperMediumModel(BaseASRModel):
    """
    ASR Model wrapper for OpenAI Whisper Medium (local execution).
    Supports GPU with FP16 and fallback to CPU.
    """
    def __init__(self, use_mock=False, **kwargs):
        super().__init__(model_name="OpenAI Whisper Medium", **kwargs)
        self.use_mock = use_mock
        self.model = None
        self.device = None
        self.load_failed = False

    def load_model(self):
        if self.load_failed:
            raise RuntimeError("Whisper model loading previously failed. Skipping initialization.")
        if self.model is not None or self.use_mock:
            return
        
        logging.info("Loading local OpenAI Whisper 'medium' model (approx. 1.5GB of weights)...")
        try:
            import torch
            # pyrefly: ignore [missing-import]
            import whisper
        except ImportError as e:
            self.load_failed = True
            logging.error("Failed to import torch or whisper. Please make sure they are installed in requirements.")
            raise e

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logging.info(f"Whisper medium loaded onto device: {self.device.upper()}")
        
        # Load the medium model onto the chosen device with fallback to CPU if CUDA OOM occurs
        try:
            self.model = whisper.load_model("medium", device=self.device)
            logging.info("Whisper medium model loaded successfully.")
        except Exception as e:
            if "out of memory" in str(e).lower() and self.device == "cuda":
                logging.warning("Whisper medium CUDA Out-Of-Memory during model load! Falling back to CPU...")
                import torch
                torch.cuda.empty_cache()
                self.device = "cpu"
                try:
                    self.model = whisper.load_model("medium", device="cpu")
                    logging.info("Whisper medium model loaded successfully on CPU.")
                except Exception as cpu_e:
                    self.load_failed = True
                    logging.error(f"Failed to load Whisper model on CPU: {cpu_e}")
                    raise cpu_e
            else:
                self.load_failed = True
                logging.error(f"Failed to load Whisper model: {e}")
                raise e

    def transcribe(self, file_path: str) -> str:
        if self.load_failed:
            raise RuntimeError("Whisper model loading/transcription previously failed. Skipping.")

        if self.use_mock:
            # Under mock mode, simulate local Whisper transcription with slight alterations
            stem = os.path.splitext(os.path.basename(file_path))[0]
            from ground_truth import GROUND_TRUTH
            gt = GROUND_TRUTH.get(stem, {}).get("text", "")
            time.sleep(0.4)
            # Add slightly different transcript style to simulate realistic benchmark variations
            if "जाना है" in gt:
                return gt.replace("जाना है", "चलना है")
            return gt

        self.load_model()
        import torch
        
        try:
            import soundfile as sf
            # Read the audio file directly into a numpy float32 array
            # to bypass the system ffmpeg requirement for Whisper's loader
            audio_data, sample_rate = sf.read(file_path, dtype='float32')
            if len(audio_data.shape) > 1:
                audio_data = audio_data.mean(axis=1) # convert stereo to mono
            
            # Whisper expects 16kHz audio. If it's different, resample using librosa.
            if sample_rate != 16000:
                logging.info(f"Resampling audio from {sample_rate}Hz to 16000Hz using librosa...")
                import librosa
                audio_data = librosa.resample(audio_data, orig_sr=sample_rate, target_sr=16000)

            # Transcribe with Hindi language guidance
            # fp16=True is only supported and beneficial on GPU (CUDA)
            fp16_supported = (self.device == "cuda")
            result = self.model.transcribe(
                audio_data,
                language="hi",
                fp16=fp16_supported
            )
            return result["text"].strip()
        except Exception as e:
            if "out of memory" in str(e).lower() and self.device == "cuda":
                logging.warning("Whisper medium CUDA Out-Of-Memory during transcription! Falling back to CPU...")
                import torch
                torch.cuda.empty_cache()
                self.device = "cpu"
                try:
                    # Reload model on CPU
                    import whisper
                    logging.info("Reloading Whisper model on CPU...")
                    self.model = whisper.load_model("medium", device="cpu")
                    # Retry transcription on CPU
                    result = self.model.transcribe(
                        audio_data,
                        language="hi",
                        fp16=False
                    )
                    return result["text"].strip()
                except Exception as cpu_e:
                    self.load_failed = True
                    logging.error(f"Failed to transcribe on CPU fallback: {cpu_e}")
                    raise cpu_e
            else:
                # If the error is fatal (like WinError 2 / missing ffmpeg), flag it so we don't retry
                self.load_failed = True
                logging.error(f"Failed to transcribe with Whisper: {str(e)}")
                raise e

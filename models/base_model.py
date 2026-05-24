import abc

class BaseASRModel(abc.ABC):
    """
    Abstract Base Class for ASR models in the benchmark pipeline.
    """
    def __init__(self, model_name: str, **kwargs):
        self.model_name = model_name

    @abc.abstractmethod
    def transcribe(self, file_path: str) -> str:
        """
        Transcribe the audio file at the given path.
        
        Args:
            file_path (str): Path to the .wav audio file.
            
        Returns:
            str: Transcribed text transcript.
        """
        pass

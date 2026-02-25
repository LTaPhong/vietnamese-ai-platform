"""
Local LLM inference engine with quantization support
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from typing import Optional, List, Dict
import logging

logger = logging.getLogger(__name__)


class LLMInference:
    """Local LLM inference with quantization support"""
    
    def __init__(
        self,
        model_name: str = "meta-llama/Llama-2-7b-chat-hf",
        use_quantization: bool = True,
        device: Optional[str] = None
    ):
        """
        Initialize LLM inference engine
        
        Args:
            model_name: HuggingFace model name
            use_quantization: Whether to use 4-bit quantization
            device: Device to run on
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.use_quantization = use_quantization and self.device == "cuda"
        
        logger.info(f"Loading LLM model: {model_name}")
        logger.info(f"Device: {self.device}, Quantization: {self.use_quantization}")
        
        # Setup quantization config
        if self.use_quantization:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
        else:
            bnb_config = None
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load model
        if self.use_quantization:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                quantization_config=bnb_config,
                device_map="auto",
                trust_remote_code=True
            )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                device_map="auto" if self.device == "cuda" else None,
                trust_remote_code=True
            )
        
        if self.device == "cpu":
            self.model = self.model.to(self.device)
        
        self.model.eval()
        logger.info("LLM model loaded successfully")
    
    def generate(
        self,
        prompt: str,
        max_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        system_prompt: Optional[str] = None
    ) -> str:
        """
        Generate response from prompt
        
        Args:
            prompt: User input prompt
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            system_prompt: System prompt for conversation
            
        Returns:
            Generated text
        """
        # Format prompt with system message if provided
        if system_prompt:
            formatted_prompt = f"System: {system_prompt}\nUser: {prompt}\nAssistant:"
        else:
            formatted_prompt = f"User: {prompt}\nAssistant:"
        
        # Tokenize
        inputs = self.tokenizer(
            formatted_prompt,
            return_tensors="pt",
            truncation=True,
            max_length=2048
        ).to(self.device)
        
        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )
        
        # Decode
        generated_text = self.tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True
        )
        
        return generated_text.strip()
    
    def chat(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """
        Chat interface with message history
        
        Args:
            messages: List of messages with 'role' and 'content'
            **kwargs: Generation parameters
            
        Returns:
            Assistant response
        """
        # Format messages
        prompt = "\n".join([
            f"{msg['role'].capitalize()}: {msg['content']}"
            for msg in messages
        ])
        prompt += "\nAssistant:"
        
        return self.generate(prompt, **kwargs)

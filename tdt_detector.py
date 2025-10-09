import numpy as np
import pywt
from scipy import signal
from scipy.stats import gaussian_kde
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import List, Tuple, Dict
import warnings
warnings.filterwarnings('ignore')


class TDTDetector:
    """
    Temporal Discrepancy Tomography (TDT) for AI-Generated Text Detection
    
    This implementation follows the methodology described in:
    "AI-Generated Text is Non-Stationary: Detection via Temporal Tomography"
    """
    
    def __init__(
        self,
        reference_model_name: str = "tiiuae/falcon-7b",
        scoring_model_name: str = "tiiuae/falcon-7b-instruct",
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        max_length: int = 512,
        debug: bool = False
    ):
        """
        Initialize TDT Detector
        
        Args:
            reference_model_name: HuggingFace model for reference
            scoring_model_name: HuggingFace model for scoring (should be different from reference)
            device: Computing device
            max_length: Maximum token length
            debug: Print debug information
        """
        self.device = device
        self.max_length = max_length
        self.debug = debug
        
        # Validate models are different
        if reference_model_name == scoring_model_name:
            print("WARNING: Using the same model for reference and scoring may produce near-zero features!")
            print("For best results, use two different models (e.g., base and instruct versions)")
        
        # Load models
        print(f"Loading models on {device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(reference_model_name)
        
        # Add padding token if not present
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        self.reference_model = AutoModelForCausalLM.from_pretrained(
            reference_model_name,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32
        ).to(device)
        self.scoring_model = AutoModelForCausalLM.from_pretrained(
            scoring_model_name,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32
        ).to(device)
        
        self.reference_model.eval()
        self.scoring_model.eval()
        
        # TDT configuration
        self.wavelet = 'cmor6-1'  # Complex Morlet wavelet with ω₀=6
        self.scales = np.arange(1, 13)  # 12 scales as per paper
        self.morphological_scales = range(0, 4)  # Scales 1-4
        self.syntactic_scales = range(4, 8)      # Scales 5-8
        self.discourse_scales = range(8, 12)     # Scales 9-12
        
        # Classifier
        self.classifier = SVC(kernel='rbf', probability=True)
        self.scaler = StandardScaler()
        self.is_fitted = False
    
    def compute_token_discrepancies(self, text: str) -> np.ndarray:
        """
        Step 1: Compute token-level discrepancy scores using t-distribution normalization
        
        Args:
            text: Input text
            
        Returns:
            Array of token-level discrepancy scores
        """
        # Tokenize
        tokens = self.tokenizer.encode(text, add_special_tokens=True, max_length=self.max_length, truncation=True)
        if len(tokens) < 10:  # Too short for meaningful analysis
            return np.array([])
        
        input_ids = torch.tensor([tokens]).to(self.device)
        
        # Compute log probabilities from both models
        with torch.no_grad():
            ref_outputs = self.reference_model(input_ids, labels=input_ids)
            score_outputs = self.scoring_model(input_ids, labels=input_ids)
            
            ref_logits = ref_outputs.logits
            score_logits = score_outputs.logits
        
        # Calculate token-level log probabilities
        ref_log_probs = torch.log_softmax(ref_logits[:, :-1, :], dim=-1)
        score_log_probs = torch.log_softmax(score_logits[:, :-1, :], dim=-1)
        
        # Get probabilities for actual tokens
        target_ids = input_ids[:, 1:]
        ref_token_log_probs = ref_log_probs.gather(2, target_ids.unsqueeze(-1)).squeeze(-1)
        score_token_log_probs = score_log_probs.gather(2, target_ids.unsqueeze(-1)).squeeze(-1)
        
        # Compute discrepancies
        discrepancies = (ref_token_log_probs - score_token_log_probs).cpu().numpy().flatten()
        
        if self.debug:
            print(f"Raw discrepancies - mean: {np.mean(discrepancies):.4f}, std: {np.std(discrepancies):.4f}")
            print(f"Raw discrepancies - min: {np.min(discrepancies):.4f}, max: {np.max(discrepancies):.4f}")
        
        # Clean initial discrepancies
        discrepancies = np.nan_to_num(discrepancies, nan=0.0, posinf=10.0, neginf=-10.0)
        
        # T-distribution normalization (robust to outliers)
        # Using degrees of freedom = 3 as suggested for heavy-tailed distributions
        from scipy.stats import t as t_dist
        df = 3
        
        # Clip extreme values before applying tanh
        discrepancies_clipped = np.clip(discrepancies, -20, 20)
        
        # Apply transformation
        tanh_values = np.tanh(discrepancies_clipped)
        # Convert to [0, 1] range
        uniform_values = (1 + tanh_values) / 2
        # Clip to avoid boundary issues
        uniform_values = np.clip(uniform_values, 0.001, 0.999)
        
        # Apply inverse CDF of t-distribution
        normalized = t_dist.ppf(uniform_values, df)
        normalized = np.nan_to_num(normalized, nan=0.0, posinf=3.0, neginf=-3.0)
        
        if self.debug:
            print(f"Normalized discrepancies - mean: {np.mean(normalized):.4f}, std: {np.std(normalized):.4f}")
        
        return normalized
    
    def continuous_signal_via_kde(self, discrepancies: np.ndarray, num_points: int = 1000) -> Tuple[np.ndarray, np.ndarray]:
        """
        Convert discrete token discrepancies to continuous signal using Gaussian KDE
        
        Args:
            discrepancies: Discrete token-level scores
            num_points: Number of points for continuous representation
            
        Returns:
            Tuple of (x_continuous, signal_continuous)
        """
        n = len(discrepancies)
        if n < 5:
            return np.array([]), np.array([])
        
        # Clean the data - remove any inf or nan values
        discrepancies = np.nan_to_num(discrepancies, nan=0.0, posinf=3.0, neginf=-3.0)
        
        # Scott's rule for bandwidth: h = n^(-1/5) * σ
        sigma = np.std(discrepancies)
        if sigma == 0 or not np.isfinite(sigma):
            sigma = 1.0
        
        bandwidth = n ** (-0.2) * sigma
        if not np.isfinite(bandwidth) or bandwidth <= 0:
            bandwidth = 0.1
        
        # Create weighted points for KDE
        # Instead of using weights parameter, replicate points based on their values
        # This creates a proper density estimation
        x_discrete = np.arange(n)
        
        # Create dataset for KDE: position values weighted by discrepancy magnitudes
        # We use the positions as the data, creating smooth interpolation
        try:
            kde = gaussian_kde(x_discrete, bw_method=bandwidth / sigma)
            
            # Generate continuous signal
            x_continuous = np.linspace(0, n-1, num_points)
            
            # Evaluate KDE and then modulate by the original signal
            density = kde(x_continuous)
            
            # Interpolate original discrepancies to continuous domain
            from scipy.interpolate import interp1d
            interpolator = interp1d(x_discrete, discrepancies, kind='cubic', 
                                   bounds_error=False, fill_value='extrapolate')
            signal_continuous = interpolator(x_continuous)
            
            # Apply smoothing via convolution with gaussian
            from scipy.ndimage import gaussian_filter1d
            signal_continuous = gaussian_filter1d(signal_continuous, sigma=bandwidth*10)
            
        except Exception as e:
            # Fallback: simple linear interpolation
            from scipy.interpolate import interp1d
            x_continuous = np.linspace(0, n-1, num_points)
            interpolator = interp1d(x_discrete, discrepancies, kind='linear', 
                                   bounds_error=False, fill_value='extrapolate')
            signal_continuous = interpolator(x_continuous)
        
        # Final safety check
        signal_continuous = np.nan_to_num(signal_continuous, nan=0.0, posinf=3.0, neginf=-3.0)
        
        return x_continuous, signal_continuous
    
    def compute_cwt_scalogram(self, signal: np.ndarray) -> np.ndarray:
        """
        Step 2: Apply Continuous Wavelet Transform to generate scalogram
        
        Args:
            signal: Continuous time-series signal
            
        Returns:
            2D scalogram W(a,b) - time-scale representation
        """
        if len(signal) == 0:
            return np.array([])
        
        # Compute CWT using Complex Morlet wavelet
        # PyWavelets uses different scale convention, adjust accordingly
        coefficients, frequencies = pywt.cwt(signal, self.scales, self.wavelet)
        
        # Scalogram is the magnitude of complex coefficients
        scalogram = np.abs(coefficients)
        
        return scalogram
    
    def extract_hierarchical_features(self, scalogram: np.ndarray) -> np.ndarray:
        """
        Step 3: Extract hierarchical features using Frobenius norm
        
        Args:
            scalogram: 2D time-scale map
            
        Returns:
            3D feature vector [E_morph, E_syn, E_disc]
        """
        if scalogram.size == 0 or scalogram.shape[0] < 12:
            return np.array([0.0, 0.0, 0.0])
        
        # Calculate energy (Frobenius norm) for each linguistic band
        # Morphological features (fine scales 1-4)
        W_morph = scalogram[self.morphological_scales, :]
        E_morph = np.linalg.norm(W_morph, 'fro')
        
        # Syntactic features (medium scales 5-8)
        W_syn = scalogram[self.syntactic_scales, :]
        E_syn = np.linalg.norm(W_syn, 'fro')
        
        # Discourse features (coarse scales 9-12)
        W_disc = scalogram[self.discourse_scales, :]
        E_disc = np.linalg.norm(W_disc, 'fro')
        
        return np.array([E_morph, E_syn, E_disc])
    
    def extract_tdt_features(self, text: str) -> np.ndarray:
        """
        Complete TDT pipeline: text -> discrepancies -> CWT -> features
        
        Args:
            text: Input text
            
        Returns:
            3D TDT feature vector
        """
        # Step 1: Token discrepancies
        discrepancies = self.compute_token_discrepancies(text)
        if len(discrepancies) == 0:
            return np.array([0.0, 0.0, 0.0])
        
        # Step 1.5: Convert to continuous signal
        x_cont, signal_cont = self.continuous_signal_via_kde(discrepancies)
        if len(signal_cont) == 0:
            return np.array([0.0, 0.0, 0.0])
        
        # Step 2: Wavelet transform
        scalogram = self.compute_cwt_scalogram(signal_cont)
        
        # Step 3: Feature extraction
        features = self.extract_hierarchical_features(scalogram)
        
        return features
    
    def fit(self, texts: List[str], labels: List[int]):
        """
        Train the SVM classifier on TDT features
        
        Args:
            texts: List of training texts
            labels: List of labels (0=human, 1=AI)
        """
        print("Extracting TDT features for training...")
        features = []
        for i, text in enumerate(texts):
            if i % 10 == 0:
                print(f"Processing {i}/{len(texts)}...")
            feat = self.extract_tdt_features(text)
            features.append(feat)
        
        features = np.array(features)
        
        # Normalize features
        features = self.scaler.fit_transform(features)
        
        # Train SVM
        print("Training SVM classifier...")
        self.classifier.fit(features, labels)
        self.is_fitted = True
        print("Training complete!")
    
    def predict(self, texts: List[str]) -> np.ndarray:
        """
        Predict whether texts are AI-generated
        
        Args:
            texts: List of texts to classify
            
        Returns:
            Array of predictions (0=human, 1=AI)
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        features = []
        for text in texts:
            feat = self.extract_tdt_features(text)
            features.append(feat)
        
        features = np.array(features)
        features = self.scaler.transform(features)
        
        return self.classifier.predict(features)
    
    def predict_proba(self, texts: List[str]) -> np.ndarray:
        """
        Predict probability of texts being AI-generated
        
        Args:
            texts: List of texts to classify
            
        Returns:
            Array of probabilities for each class
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        features = []
        for text in texts:
            feat = self.extract_tdt_features(text)
            features.append(feat)
        
        features = np.array(features)
        features = self.scaler.transform(features)
        
        return self.classifier.predict_proba(features)
    
    def detect_single(self, text: str) -> Dict:
        """
        Detect if a single text is AI-generated with detailed output
        
        Args:
            text: Input text
            
        Returns:
            Dictionary with prediction, probability, and features
        """
        features = self.extract_tdt_features(text)
        
        if not self.is_fitted:
            return {
                'features': features,
                'morphological_energy': features[0],
                'syntactic_energy': features[1],
                'discourse_energy': features[2],
                'prediction': None,
                'probability': None,
                'note': 'Model not fitted yet'
            }
        
        features_scaled = self.scaler.transform(features.reshape(1, -1))
        prediction = self.classifier.predict(features_scaled)[0]
        probability = self.classifier.predict_proba(features_scaled)[0]
        
        return {
            'features': features,
            'morphological_energy': features[0],
            'syntactic_energy': features[1],
            'discourse_energy': features[2],
            'prediction': 'AI-Generated' if prediction == 1 else 'Human',
            'ai_probability': probability[1],
            'human_probability': probability[0]
        }


# Example usage
if __name__ == "__main__":
    # Initialize detector with DIFFERENT models for meaningful comparison
    print("Initializing TDT Detector...")
    print("\nNOTE: For demonstration, we'll use gpt2 and distilgpt2 (different models)")
    print("For production use, consider: gpt2 vs gpt2-medium, or Falcon-7B vs Falcon-7B-instruct\n")
    
    detector = TDTDetector(
        reference_model_name="gpt2",           # Base model
        scoring_model_name="distilgpt2",      # Different model for comparison
        device="cpu",
        debug=True  # Enable debug output
    )
    
    # Example texts
    human_text = """
    The sky was a brilliant shade of blue as I walked through the park. 
    Children were playing on the swings, their laughter echoing across the field.
    I stopped to watch a group of ducks swimming in the pond.
    """
    
    ai_text = """
    Artificial intelligence is transforming various industries. Machine learning
    algorithms can process vast amounts of data. Deep learning models have achieved
    remarkable results in image recognition and natural language processing tasks.
    """
    
    # Extract features without training
    print("\n" + "="*70)
    print("Extracting TDT features for HUMAN text...")
    print("="*70)
    human_features = detector.extract_tdt_features(human_text)
    
    print("\n" + "="*70)
    print("Extracting TDT features for AI text...")
    print("="*70)
    ai_features = detector.extract_tdt_features(ai_text)
    
    print("\n" + "="*70)
    print("RESULTS")
    print("="*70)
    print(f"\nHuman text features: {human_features}")
    print(f"AI text features: {ai_features}")
    
    print("\n" + "-"*70)
    print("Feature breakdown:")
    print("-"*70)
    print(f"Human - Morphological: {human_features[0]:.3f}, Syntactic: {human_features[1]:.3f}, Discourse: {human_features[2]:.3f}")
    print(f"AI    - Morphological: {ai_features[0]:.3f}, Syntactic: {ai_features[1]:.3f}, Discourse: {ai_features[2]:.3f}")
    
    # Calculate differences
    diff = np.abs(human_features - ai_features)
    print(f"\nAbsolute differences: Morphological: {diff[0]:.3f}, Syntactic: {diff[1]:.3f}, Discourse: {diff[2]:.3f}")
    
    if np.sum(human_features) < 0.01 and np.sum(ai_features) < 0.01:
        print("\n⚠️  WARNING: Features are near zero!")
        print("This suggests the models are too similar or text is too short.")
        print("Try using:")
        print("  - Different model pairs (e.g., gpt2 vs gpt2-medium)")
        print("  - Longer text samples")
        print("  - Models fine-tuned on different datasets")
    else:
        print("\n✓ Features extracted successfully!")
    
    print("\n" + "="*70)
    print("Note: To use prediction, train the model with labeled data using .fit() method")
    print("="*70)
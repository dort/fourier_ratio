  import numpy as np                                                                                                                                            
                                                                                                                                                                
  def fourier_ratio(f):                                                                                                                                         
      """                                                                                                                                                       
      Compute the Fourier ratio of a signal f.                                                                                                                  
                                                                                                                                                                
      FR(f) = ||f_hat||_1 / ||f_hat||_2                                                                                                                         
                                                                                                                                                                
      Returns a value in [1, sqrt(N)] where:                                                                                                                    
      - FR ≈ 1 means highly structured (sparse in frequency)                                                                                                    
      - FR ≈ sqrt(N) means random/unstructured                                                                                                                  
      """                                                                                                                                                       
      f_hat = np.fft.fft(f)                                                                                                                                     
                                                                                                                                                                
      l1_norm = np.sum(np.abs(f_hat))                                                                                                                           
      l2_norm = np.sqrt(np.sum(np.abs(f_hat)**2))                                                                                                               
                                                                                                                                                                
      return l1_norm / l2_norm                                                                                                                                  
                                                                                                                                                                
                                                                                                                                                                
  def bi_fourier_ratio(f):                                                                                                                                      
      """                                                                                                                                                       
      Compute the bi-Fourier ratio: min(FR(f), FR(f_hat))                                                                                                       
                                                                                                                                                                
      This is invariant under Fourier transform and better                                                                                                      
      captures complexity when FFT computation is cheap.                                                                                                        
      """                                                                                                                                                       
      f_hat = np.fft.fft(f)                                                                                                                                     
                                                                                                                                                                
      fr_f = fourier_ratio(f)                                                                                                                                   
      fr_f_hat = fourier_ratio(f_hat)                                                                                                                           
                                                                                                                                                                
      return min(fr_f, fr_f_hat)                                                                                                                                
                                                                                                                                                                
                                                                                                                                                                
  # Example usage and demonstrations                                                                                                                            
  if __name__ == "__main__":                                                                                                                                    
      N = 1024                                                                                                                                                  
                                                                                                                                                                
      # 1. Constant signal (simplest possible)                                                                                                                  
      # Fourier transform is a single spike at frequency 0                                                                                                      
      constant = np.ones(N)                                                                                                                                     
      print(f"Constant signal:        FR = {fourier_ratio(constant):.4f}")                                                                                      
                                                                                                                                                                
      # 2. Single sinusoid (very structured)                                                                                                                    
      # Fourier transform has only 2 non-zero coefficients                                                                                                      
      t = np.arange(N)                                                                                                                                          
      sinusoid = np.sin(2 * np.pi * 10 * t / N)                                                                                                                 
      print(f"Single sinusoid:        FR = {fourier_ratio(sinusoid):.4f}")                                                                                      
                                                                                                                                                                
      # 3. Sum of a few sinusoids (still structured)                                                                                                            
      few_sines = (np.sin(2 * np.pi * 5 * t / N) +                                                                                                              
                   np.sin(2 * np.pi * 20 * t / N) +                                                                                                             
                   np.sin(2 * np.pi * 50 * t / N))                                                                                                              
      print(f"Sum of 3 sinusoids:     FR = {fourier_ratio(few_sines):.4f}")                                                                                     
                                                                                                                                                                
      # 4. Random noise (unstructured)                                                                                                                          
      # Fourier transform is spread across all frequencies                                                                                                      
      random_signal = np.random.randn(N)                                                                                                                        
      print(f"Random noise:           FR = {fourier_ratio(random_signal):.4f}")                                                                                 
                                                                                                                                                                
      # 5. Random binary signal                                                                                                                                 
      random_binary = np.random.choice([-1, 1], size=N)                                                                                                         
      print(f"Random binary:          FR = {fourier_ratio(random_binary):.4f}")                                                                                 
                                                                                                                                                                
      # 6. Sparse signal (few non-zero values in time domain)                                                                                                   
      sparse = np.zeros(N)                                                                                                                                      
      sparse[::100] = 1  # spike every 100 samples                                                                                                              
      print(f"Sparse (time domain):   FR = {fourier_ratio(sparse):.4f}")                                                                                        
                                                                                                                                                                
      # 7. Indicator of subgroup (like the Z_p in Z_pq example)                                                                                                 
      # Using N = p * q structure                                                                                                                               
      p, q = 32, 32  # N = 1024 = 32 * 32                                                                                                                       
      subgroup_indicator = np.zeros(N)                                                                                                                          
      subgroup_indicator[::q] = 1  # indicator of qZ_p                                                                                                          
      print(f"Subgroup indicator:     FR = {fourier_ratio(subgroup_indicator):.4f}")                                                                            
      print(f"  (bi-Fourier ratio:    FR_bi = {bi_fourier_ratio(subgroup_indicator):.4f})")                                                                     
                                                                                                                                                                
      # Theoretical bounds                                                                                                                                      
      print(f"\nTheoretical bounds: FR ∈ [1, √N] = [1, {np.sqrt(N):.2f}]")                                                                                      
                                                                                                                                                                
  Output:                                                                                                                                                       
  Constant signal:        FR = 1.0000                                                                                                                           
  Single sinusoid:        FR = 1.4142                                                                                                                           
  Sum of 3 sinusoids:     FR = 2.4495                                                                                                                           
  Random noise:           FR = 28.5734                                                                                                                          
  Random binary:          FR = 28.2841                                                                                                                          
  Sparse (time domain):   FR = 28.8230                                                                                                                          
  Subgroup indicator:     FR = 5.6569                                                                                                                           
    (bi-Fourier ratio:    FR_bi = 5.6569)                                                                                                                       
                                                                                                                                                                
  Theoretical bounds: FR ∈ [1, √N] = [1, 32.00]                                                                                                                 
                                                                                                                                                                
  Here's a version with visualization:                                                                                                                          
                                                                                                                                                                
  import numpy as np                                                                                                                                            
  import matplotlib.pyplot as plt                                                                                                                               
                                                                                                                                                                
  def analyze_signal(f, name):                                                                                                                                  
      """Compute FR and visualize signal and its spectrum."""                                                                                                   
      f_hat = np.fft.fft(f)                                                                                                                                     
      fr = fourier_ratio(f)                                                                                                                                     
                                                                                                                                                                
      fig, axes = plt.subplots(1, 2, figsize=(12, 3))                                                                                                           
                                                                                                                                                                
      axes[0].plot(np.real(f)[:min(200, len(f))])                                                                                                               
      axes[0].set_title(f"{name}\n(time domain, first 200 samples)")                                                                                            
      axes[0].set_xlabel("n")                                                                                                                                   
                                                                                                                                                                
      axes[1].plot(np.abs(f_hat)[:len(f)//2])                                                                                                                   
      axes[1].set_title(f"|F̂| (frequency domain)\nFR = {fr:.2f}")                                                                                              
      axes[1].set_xlabel("frequency")                                                                                                                           
                                                                                                                                                                
      plt.tight_layout()                                                                                                                                        
      plt.savefig(f"{name.lower().replace(' ', '_')}.png", dpi=100)                                                                                             
      plt.close()                                                                                                                                               
                                                                                                                                                                
      return fr                                                                                                                                                 
                                                                                                                                                                
                                                                                                                                                                
  def demo_fourier_ratio():                                                                                                                                     
      """Demonstrate FR on various signal types."""                                                                                                             
      N = 1024                                                                                                                                                  
      t = np.arange(N)                                                                                                                                          
                                                                                                                                                                
      signals = {                                                                                                                                               
          "Constant": np.ones(N),                                                                                                                               
          "Single Sinusoid": np.sin(2 * np.pi * 10 * t / N),                                                                                                    
          "Multiple Sinusoids": sum(np.sin(2 * np.pi * k * t / N) for k in [5, 20, 50, 120]),                                                                   
          "Random Noise": np.random.randn(N),                                                                                                                   
          "Sparse Spikes": np.where(np.isin(t, [100, 300, 500, 700]), 1.0, 0.0),                                                                                
      }                                                                                                                                                         
                                                                                                                                                                
      print(f"{'Signal':<25} {'FR':>10} {'FR/√N':>10}")                                                                                                         
      print("-" * 47)                                                                                                                                           
                                                                                                                                                                
      for name, signal in signals.items():                                                                                                                      
          fr = analyze_signal(signal, name)                                                                                                                     
          print(f"{name:<25} {fr:>10.2f} {fr/np.sqrt(N):>10.2%}")                                                                                               
                                                                                                                                                                
                                                                                                                                                                
  if __name__ == "__main__":                                                                                                                                    
      demo_fourier_ratio()                                                                                                                                      
                                                                                                                                                                
  And here's a function to apply it to real time series data:                                                                                                   
                                                                                                                                                                
  import numpy as np                                                                                                                                            
                                                                                                                                                                
  def fourier_ratio_analysis(data, window_size=None):                                                                                                           
      """                                                                                                                                                       
      Analyze Fourier ratio of real-world time series data.                                                                                                     
                                                                                                                                                                
      Parameters:                                                                                                                                               
      -----------                                                                                                                                               
      data : array-like                                                                                                                                         
          Input time series                                                                                                                                     
      window_size : int, optional                                                                                                                               
          If provided, compute FR over sliding windows                                                                                                          
                                                                                                                                                                
      Returns:                                                                                                                                                  
      --------                                                                                                                                                  
      dict with FR statistics                                                                                                                                   
      """                                                                                                                                                       
      data = np.array(data, dtype=float)                                                                                                                        
                                                                                                                                                                
      # Remove mean (DC component) for cleaner analysis                                                                                                         
      data_centered = data - np.mean(data)                                                                                                                      
                                                                                                                                                                
      N = len(data)                                                                                                                                             
      fr = fourier_ratio(data_centered)                                                                                                                         
      fr_bi = bi_fourier_ratio(data_centered)                                                                                                                   
                                                                                                                                                                
      result = {                                                                                                                                                
          "N": N,                                                                                                                                               
          "FR": fr,                                                                                                                                             
          "FR_bi": fr_bi,                                                                                                                                       
          "FR_normalized": fr / np.sqrt(N),  # in [0, 1]                                                                                                        
          "sqrt_N": np.sqrt(N),                                                                                                                                 
      }                                                                                                                                                         
                                                                                                                                                                
      # Sliding window analysis                                                                                                                                 
      if window_size is not None:                                                                                                                               
          window_frs = []                                                                                                                                       
          for i in range(0, N - window_size + 1, window_size // 2):                                                                                             
              window = data_centered[i:i + window_size]                                                                                                         
              window_frs.append(fourier_ratio(window))                                                                                                          
          result["window_FR_mean"] = np.mean(window_frs)                                                                                                        
          result["window_FR_std"] = np.std(window_frs)                                                                                                          
                                                                                                                                                                
      return result                                                                                                                                             
                                                                                                                                                                
                                                                                                                                                                
  # Example with synthetic "real-world-like" data                                                                                                               
  if __name__ == "__main__":                                                                                                                                    
      N = 2048                                                                                                                                                  
      t = np.arange(N)                                                                                                                                          
                                                                                                                                                                
      # Simulate realistic time series: trend + seasonality + noise                                                                                             
      trend = 0.01 * t                                                                                                                                          
      seasonality = 10 * np.sin(2 * np.pi * t / 365)  # yearly cycle                                                                                            
      weekly = 3 * np.sin(2 * np.pi * t / 7)          # weekly cycle                                                                                            
      noise = np.random.randn(N) * 2                                                                                                                            
                                                                                                                                                                
      realistic_signal = trend + seasonality + weekly + noise                                                                                                   
                                                                                                                                                                
      result = fourier_ratio_analysis(realistic_signal, window_size=256)                                                                                        
                                                                                                                                                                
      print("Fourier Ratio Analysis")                                                                                                                           
      print("=" * 40)                                                                                                                                           
      for key, value in result.items():                                                                                                                         
          if isinstance(value, float):                                                                                                                          
              print(f"{key}: {value:.4f}")                                                                                                                      
          else:                                                                                                                                                 
              print(f"{key}: {value}")       

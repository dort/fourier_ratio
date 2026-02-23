
import numpy as np                                                                                                                                            
import matplotlib.pyplot as plt                                                                                                                               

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
                                                                                                                                                                

"""Post-isolation 48 kHz CPU rack. One instance per live session or audition."""
import numpy as np

DEFAULTS = dict(RigOn=False, RigRadio=False, RigReact=False, RigDrive=.18, RigSpace=.14)
RATE = 48000


class Rack:
    def __init__(self, size):
        self.n = n = size // 2
        # Windowed FIR, 320–3400 Hz. Keep the previous input for overlap-save.
        t = np.arange(-160, 161)
        def lowpass(hz):
            f = 2 * hz / RATE
            return f * np.sinc(f*t)
        fir = (lowpass(3400)-lowpass(320))*np.hanning(len(t))
        self.band = np.fft.rfft(fir, 2*n)
        self.previous = np.zeros(n)
        # Deterministic early reflections and a diffuse decay, partitioned by hop.
        t = np.arange(36*n)/RATE
        ir = np.random.default_rng(17).normal(size=len(t))*np.exp(-18*t)
        ir[t < .019] = 0
        ir /= np.linalg.norm(ir)
        ir[[1008, 1536, 2208]] += [.6, -.38, .25]
        self.room = np.fft.rfft(ir.reshape(-1,n), 2*n, axis=1)
        self.history = np.zeros_like(self.room)
        self.tail = np.zeros(n)
        self.ramp = np.linspace(0,1,n)
        self.reset()

    def reset(self):
        self.history.fill(0)
        self.tail.fill(0)
        self.previous.fill(0)
        self.radio = self.drive = self.space = 0.
        self.active = False

    def process(self, pcm, cfg):
        if not cfg.get('RigOn'):
            if self.active:
                self.reset()
            return pcm
        self.active = True
        x = np.frombuffer(pcm, '<i2').astype(float)/32768
        rms = np.sqrt(np.mean(x*x))
        drive = cfg.get('RigDrive', 0.)
        space = cfg.get('RigSpace', 0.)
        if cfg.get('RigReact'):
            # Use level, not a semantic emotion label. Avoid boosting the noise floor.
            drive += .6*np.clip((rms-.08)/.20, 0, 1)
            if .002 < rms < .04:
                space += .4*(1-rms/.04)
        drive, space = np.clip([drive, space], 0, 1)
        radio = float(cfg.get('RigRadio', False))
        band = np.fft.irfft(np.fft.rfft(np.concatenate((self.previous,x)))*self.band)[self.n:]
        self.previous[:] = x
        x += (band-x)*(self.radio+(radio-self.radio)*self.ramp)
        x += (np.tanh(4*x)*.65-x)*(self.drive+(drive-self.drive)*self.ramp)
        self.history[1:] = self.history[:-1]
        self.history[0] = np.fft.rfft(x, 2*self.n)
        wet = np.fft.irfft(np.sum(self.history*self.room, axis=0))
        x += (wet[:self.n]+self.tail)*.6*(self.space+(space-self.space)*self.ramp)
        self.tail[:] = wet[self.n:]
        self.radio, self.drive, self.space = radio, drive, space
        return np.clip(np.rint(x*32768), -32768, 32767).astype('<i2').tobytes()

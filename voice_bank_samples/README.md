# O'zbekcha Dublyaj Ovozlar Bazasi (Namuna MP3 papkasi)

Shu papkaga har bir ovoz arxetipi uchun **1 ta alohida odam gapirgan 45–90 soniyalik MP3/WAV** fayl tashlang:

- `male_bass.mp3` — Qalin bass erkak (sherif, qariya, yovuz boss)
- `male_mid.mp3` — O'rta bariton erkak (bosh qahramon)
- `male_young.mp3` — Yosh yigit / ingichka erkak
- `female_mid.mp3` — Ayol (o'rta tembr)
- `female_young.mp3` — Yosh qiz (yorqin / ingichka)
- `child.mp3` — Yosh bola (6–12 yosh)

Keyin bitta buyruq bilan barchasini tozalab (Demucs fon musiqasini olib tashlaydi), ElevenLabs'ga klonlab `voice_bank.json` ga ulaysiz:

```bash
./envs/core/bin/python tools/auto_cast.py --build-bank --samples voice_bank_samples
```

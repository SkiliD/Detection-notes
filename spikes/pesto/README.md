# Spike PESTO — hors production

Ce dossier est un **spike local**, pas une intégration. Rien sous `src/` ou
`scripts/` ne l’importe, et le chemin live n’est pas modifié.

## Verdict (paquet, pas avis juridique)

- **LGPL-3.0** : pas un blocker pour un usage interne ou un service non
  distribué. Dès qu’un binaire contenant PESTO est distribué, les obligations
  LGPL s’appliquent (licence, source correspondante, possibilité de relier une
  version modifiée). À valider juridiquement avant distribution.
- **torch** : BSD-3-Clause, donc pas un blocker de licence. C’est un blocker de
  **poids** pour une distribution légère : 753,4 Mo de site-packages ici, dont
  447,5 Mo pour torch ; la roue Windows pèse 114,6 Mo et la roue Linux x86_64
  par défaut 530,7 Mo (CUDA). Le projet possède déjà numpy/scipy/soundfile : le
  surcoût marginal de PESTO est surtout torch. Ce chiffre porte sur
  l’installation des dépendances, pas sur une application gelée. Utiliser
  l’index CPU sur Linux.
- **Streaming** : le mode stateful existe (`streaming=True`), avec une bonne
  concordance des trames voisées en blocs de 1–2 s, mais sans reset au niveau
  modèle et avec des trames perdues au démarrage/aux frontières. Pas validé
  pour le live.
- **Portée** : les tailles sont celles de l’environnement installé et des roues
  PyPI ; aucun build PyInstaller/gelé n’a été mesuré. Audit limité aux paquets
  directs, pas à toutes les licences ou dépendances transitives ; le verdict
  LGPL ne remplace pas une revue juridique d’une distribution.

## Environnement isolé

Le projet n’a ni torch ni PESTO. Créer un venv séparé (ne jamais installer ces
paquets dans `.venv`) :

```bash
python -m venv /tmp/v2m-pesto-spike
/tmp/v2m-pesto-spike/Scripts/python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0 torchaudio==2.11.0
/tmp/v2m-pesto-spike/Scripts/python.exe -m pip install -r spikes/pesto/requirements.txt
```

Sous Linux, remplacer `Scripts/python.exe` par `bin/python`.

## Mesure

Depuis la racine du projet :

```bash
/tmp/v2m-pesto-spike/Scripts/python.exe spikes/pesto/measure_pesto.py \
  --audio demo.wav --audio chant.wav --isolate \
  --json spikes/pesto/results.json \
  --markdown spikes/pesto/results.md
```

`--isolate` relance chaque fichier complet et le probe de chunks dans un processus
frais : sans cela, le pic RSS d’un fichier de 60 s resterait dans la mesure du
fichier suivant. Le script mesure, sur CPU uniquement :

- le temps d’import, le chargement du modèle et la taille du paquet ;
- le temps mural, le temps CPU, le CPU moyen et le pic RSS ;
- le débit (RTF = secondes de calcul par seconde d’audio) ;
- des appels one-shot sur des blocs de 0,1 à 2 s — ce n’est pas encore le mode
  stateful ;
- la taille de l’environnement installé, les roues PyPI connues et les
  métadonnées de licence.

Le mode stateful est mesuré séparément :

```bash
/tmp/v2m-pesto-spike/Scripts/python.exe spikes/pesto/measure_streaming.py \
  --audio demo.wav --audio chant.wav \
  --json spikes/pesto/results-streaming.json \
  --markdown spikes/pesto/results-streaming.md
```

Le paquet 2.0.1 **expose bien** `load_model(..., streaming=True)` : le CQT
stateful (`StreamingCQT`) cache son padding entre les blocs. En revanche,
`pesto.predict` n’a pas d’argument `streaming` et le modèle n’a pas de méthode
de reset publique ; la voie documentée est un modèle neuf par flux, même si
`CachedPadding1d.init_cache()` permet de remettre le cache CQT à zéro à la
main. La comparaison masque les trames non
voisées (confiance > 0,5 des deux côtés). Sur les blocs de 1–2 s, l’accord de
hauteur des trames voisées va de 84,6 % à 100 % à ≤ 50 cents selon l’audio et
la taille de bloc ; le démarrage et les frontières perdent encore des trames.
Ce n’est pas une validation live.

`demo.wav` et `chant.wav` sont locaux et ignorés. Le script ajoute une prise
synthétique de 60 s en concaténant la première, pour mesurer la mémoire et le
débit sur un fichier plus long.

## Repères packaging (Windows CPU, 2026-12-06)

- site-packages isolé : **753,4 Mo** ; paquet `torch` installé : **447,5 Mo** ;
- roue PyPI Windows `torch` 2.11.0 cp312 : **114 556 047 octets** ; roue Linux
  x86_64 2.11.0 : **530 712 279 octets** (elle peut tirer CUDA) ;
- `torchaudio` Windows : **328 663 octets** ; `pesto-pitch` : **627 938 octets**.

Le chiffre Linux est celui de la roue PyPI par défaut, pas d’une roue CPU :
sur Linux, utiliser l’index CPU PyTorch pour éviter les paquets CUDA.

## Ce que le spike ne fait pas

- Il n’intègre pas PESTO dans `pipeline.py`, `observation.py`, le live ou le GUI.
- Il ne remplace pas pYIN et ne modifie aucun seuil.
- Il ne constitue pas un avis juridique : la licence et le mode de distribution
  doivent être validés avant toute intégration.
- Il n’utilise pas `torchaudio.load` : le paquet `pesto-pitch` ne déclare pas
  `torchcodec`, requis par torchaudio 2.11. Le script charge l’audio avec
  `soundfile`, ce qui est aussi le décodeur déjà utilisé par le projet.
  `pesto.predict_from_files` attrape cette erreur et **saute silencieusement**
  le fichier : la CLI PyPI ne produit alors aucune sortie.

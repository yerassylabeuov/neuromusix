![Neuromusix GUI](GUI.png)

Hello! Thank you for the interest in my project.
This is Yerassyl Abeuov’s project for Infomatrix Asia 2026 in AI programming (“Neuromusix: Adaptive Music Generation Using Reinforcement Learning”)

Neuromusix is an AI-based music generation application (written in Python) that creates original melodies based on user preferences and emotional profiles. The program analyzes musical features such as energy, complexity, depth, openness, and structure, then generates personalized compositions using music theory and algorithmic rules. Users can listen to tracks, visualize melodies, give feedback (like/dislike), and export music in MIDI, WAV, or notation formats. Over time, Neuromusix adapts to the user’s taste using reinforcement learning, making each new composition more personalized.
The manual is in the manual.txt file that can be accessed through the application.
The attribution to the soundfont is in the manual.

- Python3.11.x is mandatory (MAKE SURE THAT YOU INSTALL EVERYTHING, EVEN VENT AND REQUIREMENTS, IN PYTHON3.11. FOR MACOS, YOU SHOULD USE "python3.11" for commands in terminal.
Create a venv (virtual environment) in the folder of code to install libraries. 
  Install these libraries (in venv) by inserting this in a command line of a Python interpretator:
        pip install -r requirements.txt
  for macOS, you may need:
        python3 -m pip install -r requirements.txt

Run the code.

IMPORTANT NOTE!!! https://drive.google.com/file/d/1-CtSEzzo5ECzvRppC5jtlmoorHVKjlpA/view?usp=sharing
Sorry. You have to download the file from the link above and ADD IT TO THE FOLDER OF THE CODE if you want the program to export in WAV properly. The file is too big for GitHub. It adds synthesizer for WAV. 
Also, you need to install Fluidsynth for audio export.

To export as WAV, FluidSynth must be installed on a computer. 
To install Fluidsynth for exporting in WAV, you may use this:
-   MacOS: brew install fluidsynth (in python command line)
-   Windows: installing FluidSynth from their website (https://www.fluidsynth.org/download/) and ADDING TO THE PATH OF THE CODE
-   Linux: sudo apt install fluidsynth (in python command line)

To export as XML (musical notation), MuseScore 4 must be installed on a computer (You can download it there: https://musescore.org/en/download).
For macOS, the program finds it in the "Applications" folder.
For Windows, the programs finds it in the path ""C:/Program Files/MuseScore 4/bin/MuseScore4.exe"

Attribution: Sounfont GeneralUser GS 1.471 by Schristian Collinss - https://schristiancollins.com/generaluser.php


THIS PROGRRAM NOW HAS COPYRIGHT BY KAZAKHSTAN'S LAW.

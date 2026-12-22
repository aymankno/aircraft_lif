# aircraft_counter
Ayman Aghel - 9/14/2026

V2 = ac_superneuromat.py - SuperNeuroMAT spiking neural network        

Check out the changelog (40+ entries), now at [CHANGELOG.md](./CHANGELOG.md) !       

video1-10 - [YouTube](https://www.youtube.com/playlist?list=PLKrqNoJmfkQE)      
video11-16 - [YouTube](https://www.youtube.com/playlist?list=PLFZ9qAfyYcwE)

Note: In changelog, Video9, 10 are labeled in CSV, as in repo. Videos1-8 labeled in notes app, so while 100% accuracies may represent overfitting to location, the model is not capable of seeing the 'answer key' of videos1, video3-8. Recently added videos1-8 in CSV, but the model does not see them in training or testing; only used for scoring aircraft classification. Recently began training video2 as well for purposes of type classification, so the model does train on video2 now, updating that figure to 13/13. Planning to film more very soon.

SNN built with SuperNeuroMAT to count and classify aircraft at untowered airports by type (ex. jet, piston, helicopter) and phase of flight (takeoff, landing, touch & go) from video for airports' grant applications to improve safety. Includes a dynamic tile-zoning system for dynamic zoning of OpenCV trackers for blobs, achieved a 15/15 accuracy on unseen test footage for events, and aircraft type classification is still in progress. The ultimate goal of the project is deployment with BrainChip's AKD1500 at untowered airports to improve safety, and above a 98% accuracy: the threshold for the counter to be seen as reputable by the FAA.


Latest changes (12/14) - Organized repository, added helicopter inputs:                        

Inspired by my other project, moon_mesh, to clean up repository and make it more readable for more efficiency. Sorted everything into folders and seperated ac_superneuromat into a trifecta of files: ac_train, ac_init, and ac_test. ac_live is currently NOT working. Added helicopter inputs including off_path, blob is off of path of the dynamic learned zone, and hover, blob is 'hovering' like a helicopter would. Planning for also some type of slope thing, although not sure yet. Inputs are theoretical as no helicopter footage has been filmed; no way to test/train. Planning to add audio in future for aircraft classification + distinct sound of helicopters, as well as camera-wake.

## License
[PolyForm Noncommercial 1.0.0](LICENSE): free for personal, educational, and research use. Commercial use requires permission. Contact: aymanaghel@gmail.com

## Acknowledgements:

```bibtex
@inproceedings{date2023superneuro,
  title     = {SuperNeuro: A fast and scalable simulator for neuromorphic computing},
  author    = {Date, Prasanna and Gunaratne, Chathika and Kulkarni, Shruti R. and Patton, Robert and Coletti, Mark and Potok, Thomas},
  booktitle = {Proceedings of the 2023 International Conference on Neuromorphic Systems},
  pages     = {1--4},
  year      = {2023}
}

@misc{date2026superneuromat,
  title         = {SuperNeuroMAT: An Efficient Matrix-based Simulator for Spiking Neural Networks},
  author        = {Date, Prasanna and Zhu, Kevin and Kulkarni, Shruti and Gautam, Ashish and
                   Gunaratne, Chathika and Patton, Robert and Nitzsche, Tyler and Mulet, Ian and
                   Johnson-Scott, Zachary and Helms, Addison and Rowden, Duncan and
                   Weston, Simon and Parsa, Maryam and Schuman, Catherine and Potok, Thomas},
  year          = {2026},
  eprint        = {2608.08479},
  archivePrefix = {arXiv},
  primaryClass  = {cs.NE},
  doi           = {10.48550/arXiv.2608.08479}
}
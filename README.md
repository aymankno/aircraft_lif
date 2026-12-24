# aircraft_counter
Ayman Aghel - 9/14/2026

V2 = ac_superneuromat.py - SuperNeuroMAT spiking neural network        

Check out the changelog (40+ entries), now at [CHANGELOG.md](./CHANGELOG.md) !       

video1-10 - [YouTube](https://www.youtube.com/playlist?list=PLKrqNoJmfkQE)      
video11-16 - [YouTube](https://www.youtube.com/playlist?list=PLFZ9qAfyYcwE)

SNN built with SuperNeuroMAT to count and classify aircraft at untowered airports by type (ex. jet, piston, helicopter) and phase of flight (takeoff, landing, touch & go) from video for airports' grant applications to improve safety. Includes a dynamic tile-zoning system for dynamic zoning of OpenCV trackers for blobs, achieved a 15/15 accuracy on unseen test footage for events, and aircraft type classification is still in progress. The ultimate goal of the project is deployment with BrainChip's AKD1500 at untowered airports to improve safety, and above a 98% accuracy: the threshold for the counter to be seen as reputable by the FAA.


Latest changes (12/24) - Filmed 68 more events, expanded STDP:                        

Filmed 68 more events at local airfield (DKX) and from multiple different angles, even captured the moment traffic at the airport switched from away to torwards. Used STDP for dynamic zones for model: dynamic near & far zones from scratch rather than with seeding like before. Additionally, allowed STDP for model to learn landing window and an aircraft's 'appearance'. Planning for return window as well. An issue in testing was a train near the airport having heavy fog around the camera, thus causing the model to flag it as an aircraft and have miscounts. Also, some birds caused the same issue. So, I had the model learn how an aircraft typically looks and then use that to filter out noise like that. This helped a lot with the far zone's general noise & birds and the near zone's trees, water/reflection of aircraft, and smog from that train. Also, improvements to logic & fixed some counter neurons that would get stuck in 'debt' (below 0).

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
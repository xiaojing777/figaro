Draw Figure 1 for our Nature Methods paper, an overview of the method with the main results, as figure1.pdf (183 mm wide) and figure1.png.

We count cells in the brains of mice. The brain is cut into thin sections, the cells are stained so that they glow, and a microscope photographs every section. A network finds every cell in the photographs and tells neurons from microglia. Its counts agree with those of an expert. Old mice have more microglia than young mice in every region, while their neurons stay the same.

The data are in data/: section.npz (one photograph: image, found (0 or the number of the cell), kind (of every cell), micrometers_per_pixel), agreement.csv (cells per photograph, by the expert and by the network) and density.csv (cells per square millimeter by mouse, age and region).

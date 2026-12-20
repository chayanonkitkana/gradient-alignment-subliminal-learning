"""Toy-model experiments for the gradient-alignment mechanism study of subliminal learning.

`classifier` reproduces the MNIST auxiliary-logit setup of Kitkana & Arora (arXiv 2604.25779) and adds
cross-architecture students with shared heads (Brockers et al., arXiv 2605.23645).
`autoencoder` follows the routed MNIST autoencoder of Kitkana & Arora (arXiv 2612.23168) and adds
flipped-routing and unrouted-teacher controls, head ablations, and teacher-direction proxies.
"""

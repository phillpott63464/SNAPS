# MARS 1.2 + MARSgui 1.0 (Zweckstetter lab, Max Planck Institute, Göttingen)
# layered on top of the existing NMRPipe image (nmrpipe-ready, Ubuntu 20.04, amd64).
#
# Contents of the MPI tarballs:
#   mars, calcJC-S2      32-bit i386 ELF, need only libc + libm
#   runmars              Perl driver that calls gawk scripts via $MARSHOME
#   marsgui-1.0-linux    32-bit i386 freeWrap/Tk binary, needs i386 X11/Xft libs
#   *-MAC* binaries      PowerPC Mach-O - unusable on a current Mac
#
# On Apple Silicon the image runs under Rosetta/QEMU amd64 emulation, like nmrpipe-ready.
# MARS is free for academic use; commercial users need a licence from Max-Planck-Innovation.

ARG BASE_IMAGE=nmrpipe-ready
# platform is set by 'docker build --platform linux/amd64' in mars-docker.sh
FROM ${BASE_IMAGE}

USER root
ENV DEBIAN_FRONTEND=noninteractive

RUN dpkg --add-architecture i386 \
 && apt-get update \
 && apt-get install -y --no-install-recommends \
        libc6:i386 \
        perl gawk \
        libx11-6:i386 libxss1:i386 libxext6:i386 libxft2:i386 libxrender1:i386 \
        libfreetype6:i386 libfontconfig1:i386 fontconfig fonts-dejavu-core \
 && update-alternatives --set awk /usr/bin/gawk \
 && rm -rf /var/lib/apt/lists/*

# Tarballs are copied into the build context by mars-docker.sh (from ~/Downloads, or downloaded from the MPI site)
COPY mars-1.2_linux.tar.gz marsgui-1.0.tar.gz /tmp/

RUN tar --no-same-owner -xzf /tmp/mars-1.2_linux.tar.gz -C /opt \
 && tar --no-same-owner -xzf /tmp/marsgui-1.0.tar.gz -C /opt \
 && rm /tmp/*.tar.gz \
 # strip macOS AppleDouble (._*) and editor backup files shipped in the archives
 && find /opt/mars-1.2_linux /opt/marsgui-1.0 \( -name '._*' -o -name '*~' \) -delete \
 && ln -s /opt/mars-1.2_linux /opt/mars \
 && ln -s /opt/marsgui-1.0 /opt/marsgui \
 && chmod -R a+rX /opt/mars-1.2_linux /opt/marsgui-1.0 \
 && chmod a+x /opt/mars/bin/* /opt/marsgui/marsgui-1.0-linux /opt/marsgui/bin/tknedit_linux \
 # runmars/runmars_noIter are a2p output using '$[ = 1' (1-based arrays), a fatal error since Perl 5.30.
 # Only @Fld (split fields) and $ARGV[1] depend on it: pad @Fld with a dummy element 0 and use $ARGV[0].
 && sed -i \
        -e 's/^\$\[ = 1;.*/# $[ = 1; removed for Perl >= 5.30: @Fld padded with a dummy element 0 instead/' \
        -e "s/@Fld = split(' ', \$_, 9999);/@Fld = ('', split(' ', \$_, 9999));/" \
        -e 's/\$ARGV\[1\]/$ARGV[0]/g' \
        /opt/mars/bin/runmars /opt/mars/bin/runmars_noIter \
 && perl -c /opt/mars/bin/runmars && perl -c /opt/mars/bin/runmars_noIter \
 # fail the build early if any i386 library is missing
 && for f in /opt/mars/bin/mars /opt/mars/bin/calcJC-S2 /opt/marsgui/marsgui-1.0-linux; do \
        if ldd "$f" | grep 'not found'; then echo "missing libraries for $f"; exit 1; fi; \
    done \
 # tcsh users of the base image (nmrpipe-ready sources /etc/csh.cshrc) get MARS too
 && if [ -f /etc/csh.cshrc ]; then \
        printf 'setenv MARSHOME /opt/mars/bin\nsetenv LC_NUMERIC C\nset path = ($path /opt/mars/bin /opt/marsgui)\n' >> /etc/csh.cshrc; \
    fi

ENV MARSHOME=/opt/mars/bin \
    LC_NUMERIC=C \
    PATH=$PATH:/opt/mars/bin:/opt/marsgui

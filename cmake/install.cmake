# Install rules and the CMake package: find_package(HwyMyPFFFT CONFIG) then
# link HwyMyPFFFT::hwymypffft.

include(CMakePackageConfigHelpers)

set(HWYMYPFFFT_PACKAGE_DIR ${CMAKE_INSTALL_LIBDIR}/cmake/HwyMyPFFFT)

install(TARGETS hwymypffft_core hwymypffft EXPORT HwyMyPFFFTTargets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
if(HWYMYPFFFT_BUILD_EXT)
  install(TARGETS hwymypffft_ext EXPORT HwyMyPFFFTTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  )
  install(FILES ${PROJECT_SOURCE_DIR}/third_party/pocketfft/LICENSE.md
    DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/pocketfft
  )
endif()
if(HWYMYPFFFT_BUILD_PFFFT_COMPAT)
  install(TARGETS hwymypffft_pffft EXPORT HwyMyPFFFTTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  )
  # Upstream's header names, in a folder of this project: a real PFFFT installed
  # in the same prefix keeps its include/pffft.
  if(HWYMYPFFFT_BUILD_PFFASTCONV)
    install(TARGETS hwymypffft_pffastconv EXPORT HwyMyPFFFTTargets
      ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    )
    # Its notice words the conditions differently from LICENSE.
    install(FILES ${PROJECT_SOURCE_DIR}/compat/upstream/LICENSE.pffastconv
      DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/HwyMyPFFFT
    )
    set(HWYMYPFFFT_COMPAT_HEADER_PATTERN "*.h*")
  else()
    set(HWYMYPFFFT_COMPAT_HEADER_PATTERN "pffft*.h*")
  endif()
  install(DIRECTORY ${PROJECT_SOURCE_DIR}/compat/include/pffft
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/hwymypffft/compat
    FILES_MATCHING PATTERN "${HWYMYPFFFT_COMPAT_HEADER_PATTERN}"
  )
endif()
if(HWYMYPFFFT_BUILD_C_API)
  set(HWYMYPFFFT_HEADER_PATTERN "*.h*")
else()
  set(HWYMYPFFFT_HEADER_PATTERN "*.hpp")
endif()
if(HWYMYPFFFT_BUILD_EXT)
  install(DIRECTORY ${PROJECT_SOURCE_DIR}/include/hwymypffft
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    FILES_MATCHING PATTERN "${HWYMYPFFFT_HEADER_PATTERN}"
  )
else()
  install(DIRECTORY ${PROJECT_SOURCE_DIR}/include/hwymypffft
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    FILES_MATCHING PATTERN "${HWYMYPFFFT_HEADER_PATTERN}"
    PATTERN "ext" EXCLUDE
  )
endif()
# BSD 3-Clause asks binary redistributions to carry the notices, ours and those
# of the Highway installed with the library.
install(FILES
  ${PROJECT_SOURCE_DIR}/LICENSE
  ${PROJECT_SOURCE_DIR}/THIRD_PARTY_NOTICES.md
  DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/HwyMyPFFFT
)
install(FILES ${highway_SOURCE_DIR}/LICENSE
  DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/hwy
)

install(EXPORT HwyMyPFFFTTargets
  NAMESPACE HwyMyPFFFT::
  DESTINATION ${HWYMYPFFFT_PACKAGE_DIR}
)
configure_package_config_file(
  ${CMAKE_CURRENT_LIST_DIR}/HwyMyPFFFTConfig.cmake.in
  ${PROJECT_BINARY_DIR}/HwyMyPFFFTConfig.cmake
  INSTALL_DESTINATION ${HWYMYPFFFT_PACKAGE_DIR}
)
# Before 1.0 a minor release may break the API.
write_basic_package_version_file(
  ${PROJECT_BINARY_DIR}/HwyMyPFFFTConfigVersion.cmake
  COMPATIBILITY SameMinorVersion
)
install(FILES
  ${PROJECT_BINARY_DIR}/HwyMyPFFFTConfig.cmake
  ${PROJECT_BINARY_DIR}/HwyMyPFFFTConfigVersion.cmake
  DESTINATION ${HWYMYPFFFT_PACKAGE_DIR}
)

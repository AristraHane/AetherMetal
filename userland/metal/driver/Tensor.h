// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#import "Buffer.h"

NS_ASSUME_NONNULL_BEGIN

@interface AdrenoTensor : AdrenoResource <MTLTensor>
- (nullable instancetype)initWithDevice:(AdrenoDevice *)device
                             descriptor:(MTLTensorDescriptor *)descriptor
                                 buffer:(nullable AdrenoBuffer *)buffer
                                 offset:(NSUInteger)offset
                            attachments:(nullable MTLTensorBufferAttachments *)attachments
                                  error:(NSError * _Nullable * _Nullable)error;
@end

@class AdrenoBlitEncoder;
bool copyTensor(AdrenoBlitEncoder *encoder, AdrenoDevice *device,
                id<MTLTensor> source, MTLTensorExtents *from, MTLTensorExtents *size, MTLTensorPlaneType sourcePlane,
                id<MTLTensor> target, MTLTensorExtents *to, MTLTensorExtents *extent, MTLTensorPlaneType targetPlane);

NS_ASSUME_NONNULL_END
